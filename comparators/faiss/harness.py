"""The faiss comparator of the serving stage (D027, D060), in process.

build: builds one HNSW index over the rows of a build directory of cmd/build
(vectors.f32 and docid, read with numpy.memmap) with M 16 and efConstruction
200, its levels drawn from --seed, on --threads OpenMP threads, and writes it
with a JSON summary: the seconds of the build, the process's peak RSS, and
the versions. Kinds:
  flat    IndexHNSWFlat, inner product
  sq8     IndexRefineFlat over IndexHNSWSQ with 8-bit scalar quantization
          (each dimension's minimum and maximum, as the int8 code of SPEC §7)
  binary  IndexBinaryHNSW over the binary code of SPEC §7 (a bit set where the
          component is positive)

search: searches every query of --qids (default the test queries in ID order)
--passes times, one query per call on one OpenMP thread, at each ef of --ef,
and times each call with perf_counter_ns: from the query vector in memory to
the 10 document IDs, the binary code's rescoring and the mapping of rows to
IDs included. The first --discard passes are left out of the times file. It
writes, per ef, the run of the last pass and the times of the others, and a
JSON summary with the process's CPU affinity as it ran. Per ef, efEF.jsonl
also holds every pass's times in the records of cmd/serve -times
(internal/serve.TimeRecord): passes counted from 0, the discarded ones
included, config --config (default faiss-KIND-efEF), seed --seed, the whole
time as total_ns and the stages 0. The quantized kinds
rescore ef candidates in float32: sq8 through IndexRefineFlat with k_factor
ef / k over the HNSW search at efSearch ef; binary by the harness, over the
ef candidates of the HNSW search at efSearch ef.

exact: searches the vectors a flat index stores, exhaustively, for the check
of D060 against this system's exact search.

Scores are printed as the shortest decimals that read back as the same
float32. Run it with -I from outside this directory.
"""

import argparse
import json
import os
import platform
import resource
import sys
import time

import faiss
import numpy as np

M = 16
EF_CONSTRUCTION = 200
KINDS = ("flat", "sq8", "binary")


def rows(build):
    """The document IDs and the memmapped vectors of a build directory."""
    with open(os.path.join(build, "docid"), encoding="utf-8") as f:
        ids = f.read().split("\n")
    if ids and ids[-1] == "":
        ids.pop()
    path = os.path.join(build, "vectors.f32")
    size = os.path.getsize(path)
    if not ids or size % (4 * len(ids)):
        raise SystemExit(f"{path}: {size} bytes for {len(ids)} rows")
    dim = size // (4 * len(ids))
    return ids, np.memmap(path, dtype="<f4", mode="r", shape=(len(ids), dim))


def binary_code(x):
    """SPEC §7's binary code: bit i of byte j is dimension 8j + i, set where the
    component is positive."""
    return np.packbits(x > 0, axis=-1, bitorder="little")


def new_index(kind, dim, seed):
    if kind == "flat":
        index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        hnsw = index
    elif kind == "sq8":
        hnsw = faiss.IndexHNSWSQ(dim, faiss.ScalarQuantizer.QT_8bit, M, faiss.METRIC_INNER_PRODUCT)
        index = faiss.IndexRefineFlat(hnsw)
    elif kind == "binary":
        if dim % 8:
            raise SystemExit(f"dimension {dim} is not a multiple of 8")
        index = faiss.IndexBinaryHNSW(dim, M)
        hnsw = index
    else:
        raise SystemExit(f"kind {kind}: want one of {KINDS}")
    hnsw.hnsw.efConstruction = EF_CONSTRUCTION
    hnsw.hnsw.rng = faiss.RandomGenerator(seed)
    return index, hnsw


def versions():
    return {"faiss": faiss.__version__, "numpy": np.__version__, "python": platform.python_version()}


def affinity():
    allowed = ""
    with open("/proc/self/status", encoding="ascii") as f:
        for line in f:
            if line.startswith("Cpus_allowed_list:"):
                allowed = line.split(":", 1)[1].strip()
    return {"sched_getaffinity": sorted(os.sched_getaffinity(0)), "cpus_allowed_list": allowed}


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def cmd_build(a):
    faiss.omp_set_num_threads(a.threads)
    ids, x = rows(a.build)
    index, _ = new_index(a.kind, x.shape[1], a.seed)
    start = time.perf_counter()
    if a.kind == "binary":
        index.add(binary_code(x))
    else:
        if a.kind == "sq8":
            index.train(x)
        index.add(x)
    secs = time.perf_counter() - start
    if a.kind == "binary":
        faiss.write_index_binary(index, a.out)
    else:
        faiss.write_index(index, a.out)
    summary = {"kind": a.kind, "seed": a.seed, "m": M, "ef_construction": EF_CONSTRUCTION, "threads": a.threads,
               "rows": len(ids), "dim": int(x.shape[1]), "build_s": secs, "peak_rss_bytes": peak_rss_bytes(),
               "versions": versions(), "affinity": affinity()}
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")


def read_queries(qdir, qids_file):
    index = faiss.read_index(os.path.join(qdir, "index"))
    vecs = index.reconstruct_n(0, index.ntotal)
    with open(os.path.join(qdir, "docid"), encoding="utf-8") as f:
        qids = f.read().split()
    if len(qids) != len(vecs):
        raise SystemExit(f"{qdir}: {len(qids)} IDs for {len(vecs)} vectors")
    by = {q: vecs[i] for i, q in enumerate(qids)}
    order = sorted(by)
    if qids_file:
        with open(qids_file, encoding="utf-8") as f:
            order = f.read().split()
        missing = [q for q in order if q not in by]
        if missing:
            raise SystemExit(f"{len(missing)} queries without a vector, the first {missing[0]}")
    return order, np.stack([by[q] for q in order]).astype("<f4")


def searcher(kind, index, x, ids, ef, k):
    """A function of one query vector (1 × dim) that returns its hits: (ID,
    score) pairs, best first."""
    if kind == "flat":
        params = faiss.SearchParametersHNSW(efSearch=ef)

        def search(q):
            d, i = index.search(q, k, params=params)
            return [(ids[r], s) for r, s in zip(i[0], d[0]) if r >= 0]
    elif kind == "sq8":
        params = faiss.IndexRefineSearchParameters(k_factor=ef / k, base_index_params=faiss.SearchParametersHNSW(efSearch=ef))

        def search(q):
            d, i = index.search(q, k, params=params)
            return [(ids[r], s) for r, s in zip(i[0], d[0]) if r >= 0]
    else:
        params = faiss.SearchParametersHNSW(efSearch=ef)

        def search(q):
            _, i = index.search(binary_code(q), ef, params=params)
            cand = i[0][i[0] >= 0]
            s = x[cand] @ q[0]
            top = np.argsort(-s, kind="stable")[:k]
            return [(ids[cand[t]], s[t]) for t in top]
    return search


def write_run(f, qid, hits, tag):
    for rank, (doc, score) in enumerate(hits, 1):
        f.write(f"{qid} Q0 {doc} {rank} {float32_text(score)} {tag}\n")


def float32_text(v):
    """The shortest decimal that reads back as the same float32."""
    return str(np.float32(v))


def read_index(kind, path):
    index = faiss.read_index_binary(path) if kind == "binary" else faiss.read_index(path)
    return index


def cmd_search(a):
    faiss.omp_set_num_threads(1)
    if a.discard >= a.passes:
        raise SystemExit("--discard must leave at least one pass")
    ids, x = rows(a.build)
    index = read_index(a.kind, a.index)
    if index.ntotal != len(ids):
        raise SystemExit(f"index of {index.ntotal} vectors, build of {len(ids)} rows")
    qids, qv = read_queries(a.queries, a.qids)
    os.makedirs(a.out, exist_ok=False)
    summary = {"kind": a.kind, "index": a.index, "k": a.k, "passes": a.passes, "discard": a.discard, "queries": len(qids),
               "versions": versions(), "affinity_start": affinity(), "omp_threads": faiss.omp_get_max_threads(), "ef": {}}
    for ef in a.ef:
        if ef < a.k:
            raise SystemExit(f"ef {ef} below k {a.k}")
        search = searcher(a.kind, index, x, ids, ef, a.k)
        times = np.zeros((a.passes, len(qids)), dtype=np.int64)
        hits = [None] * len(qids)
        for p in range(a.passes):
            for j in range(len(qids)):
                q = qv[j:j + 1]
                t0 = time.perf_counter_ns()
                h = search(q)
                times[p, j] = time.perf_counter_ns() - t0
                hits[j] = h
        with open(os.path.join(a.out, f"ef{ef}.run"), "w", encoding="utf-8") as f:
            for q, h in zip(qids, hits):
                write_run(f, q, h, f"faiss-{a.kind}-ef{ef}")
        with open(os.path.join(a.out, f"ef{ef}.times.tsv"), "w", encoding="utf-8") as f:
            f.write("qid\tpass\tns\n")
            for p in range(a.discard, a.passes):
                for j, q in enumerate(qids):
                    f.write(f"{q}\t{p - a.discard + 1}\t{times[p, j]}\n")
        config = a.config or f"faiss-{a.kind}-ef{ef}"
        with open(os.path.join(a.out, f"ef{ef}.jsonl"), "w", encoding="utf-8") as f:
            for p in range(a.passes):
                for j, q in enumerate(qids):
                    f.write(json.dumps({"config": config, "seed": a.seed, "pass": p, "query": q, "total_ns": int(times[p, j]),
                                        "encode_ns": 0, "bm25_ns": 0, "dense_ns": 0, "fuse_ns": 0}) + "\n")
        kept = times[a.discard:]
        summary["ef"][str(ef)] = {"mean_ms_per_pass": [float(t.mean()) / 1e6 for t in kept]}
    summary["affinity_end"] = affinity()
    summary["peak_rss_bytes"] = peak_rss_bytes()
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")


def cmd_exact(a):
    ids, _ = rows(a.build)
    index = faiss.read_index(a.index)
    hnsw = faiss.downcast_index(index)
    if not isinstance(hnsw, faiss.IndexHNSWFlat):
        raise SystemExit("exact needs the flat kind's index")
    storage = faiss.downcast_index(hnsw.storage)
    if storage.ntotal != len(ids):
        raise SystemExit(f"index of {storage.ntotal} vectors, build of {len(ids)} rows")
    qids, qv = read_queries(a.queries, a.qids)
    d, i = storage.search(qv, a.k)
    with open(a.run, "w", encoding="utf-8") as f:
        for j, q in enumerate(qids):
            write_run(f, q, [(ids[r], s) for r, s in zip(i[j], d[j]) if r >= 0], "faiss-exact")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--build", required=True, help="build directory of cmd/build")
    b.add_argument("--kind", required=True, choices=KINDS)
    b.add_argument("--seed", required=True, type=int, help="seed of the levels")
    b.add_argument("--threads", type=int, default=8)
    b.add_argument("--out", required=True, help="index file; its summary goes to OUT.json")
    s = sub.add_parser("search")
    s.add_argument("--build", required=True)
    s.add_argument("--kind", required=True, choices=KINDS)
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True, help="query vectors, a faiss flat index directory")
    s.add_argument("--qids", help="the queries, one ID a line, in the order searched")
    s.add_argument("--ef", required=True, type=lambda v: [int(e) for e in v.split(",")], help="comma-separated")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--config", help="config of the times' records (default faiss-KIND-efEF)")
    s.add_argument("--seed", type=int, default=0, help="seed of the times' records, the build's")
    s.add_argument("--passes", type=int, default=5)
    s.add_argument("--discard", type=int, default=1)
    s.add_argument("--out", required=True, help="output directory, which must not exist")
    e = sub.add_parser("exact")
    e.add_argument("--build", required=True)
    e.add_argument("--index", required=True, help="an index of the flat kind")
    e.add_argument("--queries", required=True)
    e.add_argument("--qids")
    e.add_argument("--k", type=int, default=10)
    e.add_argument("--run", required=True)
    a = p.parse_args(argv)
    {"build": cmd_build, "search": cmd_search, "exact": cmd_exact}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
