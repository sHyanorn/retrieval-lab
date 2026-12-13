"""Tests of Harness.java on small random builds. They need JAVA (a JDK 21 java)
and ANSERINI_JAR (Anserini 2.3.0's fat jar) in the environment and are
skipped without them. Run with the faiss harness's environment:
uv run --frozen --project ../faiss pytest -q -p no:cacheprovider."""

import json
import os
import struct
import subprocess

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
JAVA = os.environ.get("JAVA")
JAR = os.environ.get("ANSERINI_JAR")
pytestmark = pytest.mark.skipif(not (JAVA and JAR), reason="JAVA and ANSERINI_JAR not set")
N, DIM, NQ = 3000, 32, 20  # above the size under which Lucene 10.5 builds no graph (ln(n) * 100 >= n)


def harness(*args):
    cmd = [JAVA, "-cp", JAR, "-Xms1g", "-Xmx1g", "--add-modules", "jdk.incubator.vector",
           "--enable-native-access=ALL-UNNAMED", "-Dslf4j.internal.verbosity=WARN", os.path.join(HERE, "Harness.java"), *args]
    subprocess.run(cmd, check=True, capture_output=True)


def write_faiss_flat(path, ids, v):
    os.makedirs(path)
    n, d = v.shape
    with open(os.path.join(path, "index"), "wb") as f:
        f.write(b"IxFI" + struct.pack("<iqqqBiQ", d, n, 0, 0, 1, 0, n * d))
        f.write(v.astype("<f4").tobytes())
    with open(os.path.join(path, "docid"), "w", encoding="utf-8") as f:
        f.write("".join(i + "\n" for i in ids))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(11)
    x = rng.standard_normal((N, DIM)).astype("<f4")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ids = [f"doc{i:04d}" for i in range(N)]
    rng.shuffle(ids)
    build = d / "build"
    build.mkdir()
    (build / "docid").write_text("".join(i + "\n" for i in ids))
    x.tofile(build / "vectors.f32")
    q = rng.standard_normal((NQ, DIM)).astype("<f4")
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    qids = [f"q{i:02d}" for i in range(NQ)]
    write_faiss_flat(str(d / "queries"), qids, q)
    s = q @ x.T
    want = {qid: [ids[r] for r in sorted(range(N), key=lambda r: (-s[j, r], ids[r]))[:10]] for j, qid in enumerate(qids)}
    return {"dir": d, "build": str(build), "queries": str(d / "queries"), "want": want, "s": s, "ids": ids, "qids": qids}


# internal/serve.TimeRecord's fields, in its order.
TIME_FIELDS = ["config", "seed", "pass", "query", "total_ns", "encode_ns", "bm25_ns", "dense_ns", "fuse_ns"]


def read_run(path):
    run = {}
    for line in open(path, encoding="utf-8"):
        q, _, doc, rank, score, _ = line.split()
        run.setdefault(q, []).append((doc, float(score)))
    return run


@pytest.fixture(scope="module")
def float_index(data):
    out = str(data["dir"] / "float32")
    harness("index-hnsw", "--build", data["build"], "--kind", "float32", "--seed", "1", "--threads", "2", "--out", out)
    return out


def test_index_summary(data, float_index):
    s = json.load(open(float_index + ".json"))
    assert s["rows"] == N and s["dim"] == DIM and s["seed"] == 1 and s["rand_seed"] == 1
    assert s["threads"] == 2 and s["merge_workers"] == 2  # --merge-workers defaults to --threads
    assert abs(s["add_s"] + s["merge_s"] - s["build_s"]) < 1e-3
    assert s["lucene"] == "10.5.0"
    assert "-Xmx1g" in s["jvm_args"]


def test_search_at_full_ef_is_exact(data, float_index):
    out = data["dir"] / "search"
    harness("search-hnsw", "--index", float_index, "--queries", data["queries"], "--ef", f"10,{N}", "--passes", "3",
            "--discard", "1", "--out", str(out))
    run = read_run(out / f"ef{N}.run")
    assert {q: [d for d, _ in hs] for q, hs in run.items()} == data["want"]
    row = {doc: r for r, doc in enumerate(data["ids"])}
    for j, q in enumerate(data["qids"]):
        for doc, score in run[q]:
            assert abs(score - (1 + data["s"][j, row[doc]]) / 2) < 1e-6  # Lucene's DOT_PRODUCT score
    times = (out / f"ef{N}.times.tsv").read_text().splitlines()
    assert times[0] == "qid\tpass\tns" and len(times) == 1 + 2 * NQ
    # cmd/serve -times's records: the one discarded pass and the timed ones.
    recs = [json.loads(line) for line in (out / f"ef{N}.jsonl").read_text().splitlines()]
    assert len(recs) == 3 * NQ
    assert all(list(r) == TIME_FIELDS for r in recs)
    assert {r["pass"] for r in recs} == {0, 1, 2} and {r["config"] for r in recs} == {f"lucene-ef{N}"}
    assert all(r["seed"] == 0 and r["total_ns"] > 0 and r["dense_ns"] == 0 for r in recs)
    assert [r["query"] for r in recs[:NQ]] == data["qids"]
    s = json.load(open(out / "summary.json"))
    assert len(s["searches"][f"ef{N}"]["mean_ms_per_pass"]) == 2
    assert s["affinity_start"]["cpus_allowed_list"]


def test_times_keep_the_last_discarded_pass(data, float_index):
    # Of 4 passes with 2 discarded, the records hold passes 1 to 3 as 0 to 2,
    # so that D045's reader, which leaves out pass 0, keeps the timed passes.
    out = data["dir"] / "search-discard"
    harness("search-hnsw", "--index", float_index, "--queries", data["queries"], "--ef", "10", "--passes", "4",
            "--discard", "2", "--out", str(out))
    recs = [json.loads(line) for line in (out / "ef10.jsonl").read_text().splitlines()]
    assert len(recs) == 3 * NQ and [r["pass"] for r in recs] == [p for p in range(3) for _ in range(NQ)]
    rows = [line.split("\t") for line in (out / "ef10.times.tsv").read_text().splitlines()[1:]]
    assert {(q, int(p)): int(ns) for q, p, ns in rows} == {(r["query"], r["pass"]): r["total_ns"] for r in recs if r["pass"] > 0}


def test_times_config_and_seed(data, float_index):
    out = data["dir"] / "search-cfg"
    harness("search-hnsw", "--index", float_index, "--queries", data["queries"], "--ef", "10", "--passes", "1",
            "--discard", "0", "--config", "c1", "--seed", "1", "--out", str(out))
    recs = [json.loads(line) for line in (out / "ef10.jsonl").read_text().splitlines()]
    assert len(recs) == NQ and {(r["config"], r["seed"]) for r in recs} == {("c1", 1)}


def test_exact(data, float_index):
    harness("exact", "--index", float_index, "--queries", data["queries"], "--run", str(data["dir"] / "exact.run"))
    run = read_run(data["dir"] / "exact.run")
    assert {q: [d for d, _ in hs] for q, hs in run.items()} == data["want"]


def test_int8_index(data):
    out = str(data["dir"] / "int8")
    harness("index-hnsw", "--build", data["build"], "--kind", "int8", "--seed", "2", "--threads", "2", "--out", out)
    harness("search-hnsw", "--index", out, "--queries", data["queries"], "--ef", str(N), "--passes", "2",
            "--discard", "1", "--out", str(data["dir"] / "int8-search"))
    run = read_run(data["dir"] / "int8-search" / f"ef{N}.run")
    # Without rescoring, int8 finds most of the exact top 10 at full ef.
    found = sum(len(set(d for d, _ in run[q]) & set(data["want"][q])) for q in data["qids"])
    assert found >= 0.8 * 10 * NQ


def test_seed_sets_levels(data):
    """One thread and the same seed give the same graph, another seed another:
    HnswGraphBuilder draws the levels from randSeed. The graphs are compared
    by their searches at ef 10, since the files hold random segment IDs."""
    runs = []
    for name, seed in (("s1a", 1), ("s1b", 1), ("s2", 2)):
        out = data["dir"] / name
        harness("index-hnsw", "--build", data["build"], "--kind", "float32", "--seed", str(seed), "--threads", "1", "--out", str(out))
        harness("search-hnsw", "--index", str(out), "--queries", data["queries"], "--ef", "10", "--passes", "1",
                "--discard", "0", "--out", str(data["dir"] / (name + "-search")))
        runs.append((data["dir"] / (name + "-search") / "ef10.run").read_text())
    assert runs[0] == runs[1]
    assert runs[0] != runs[2]


@pytest.mark.parametrize("kind", ["float32", "int8"])
def test_merge_workers(data, kind):
    """Merged on one thread or on three, the index holds every row, and with
    the vectors as they are (float32) a search at full ef is exact."""
    for w in (1, 3):
        out = data["dir"] / f"merge-{kind}-{w}"
        harness("index-hnsw", "--build", data["build"], "--kind", kind, "--seed", "1", "--threads", "3",
                "--merge-workers", str(w), "--out", str(out))
        s = json.load(open(str(out) + ".json"))
        assert s["merge_workers"] == w and s["threads"] == 3 and s["rows"] == N
        harness("search-hnsw", "--index", str(out), "--queries", data["queries"], "--ef", str(N), "--passes", "1",
                "--discard", "0", "--out", str(data["dir"] / f"merge-{kind}-{w}-search"))
        run = read_run(data["dir"] / f"merge-{kind}-{w}-search" / f"ef{N}.run")
        if kind == "float32":
            assert {q: [d for d, _ in hs] for q, hs in run.items()} == data["want"]
        else:
            found = sum(len(set(d for d, _ in run[q]) & set(data["want"][q])) for q in data["qids"])
            assert found >= 0.8 * 10 * NQ


def test_merge_workers_refused(data):
    with pytest.raises(subprocess.CalledProcessError):
        harness("index-hnsw", "--build", data["build"], "--kind", "float32", "--seed", "1", "--threads", "2",
                "--merge-workers", "0", "--out", str(data["dir"] / "merge-0"))
