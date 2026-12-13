"""Tests of harness.py on small random builds. Run with uv from this directory:
uv run --frozen pytest -q -p no:cacheprovider."""

import json
import os
import sys

import faiss
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402

N, DIM, NQ = 600, 32, 25


# internal/serve.TimeRecord's fields, in its order.
TIME_FIELDS = ["config", "seed", "pass", "query", "total_ns", "encode_ns", "bm25_ns", "dense_ns", "fuse_ns"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(7)
    x = rng.standard_normal((N, DIM)).astype("<f4")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    build = d / "build"
    build.mkdir()
    ids = [f"doc{i:04d}" for i in range(N)]
    rng.shuffle(ids)  # IDs out of row order
    (build / "docid").write_text("".join(i + "\n" for i in ids))
    x.tofile(build / "vectors.f32")
    q = rng.standard_normal((NQ, DIM)).astype("<f4")
    qdir = d / "queries"
    qdir.mkdir()
    flat = faiss.IndexFlatIP(DIM)
    flat.add(q)
    faiss.write_index(flat, str(qdir / "index"))
    qids = [f"q{i:02d}" for i in range(NQ)]
    (qdir / "docid").write_text("".join(i + "\n" for i in qids))
    return {"dir": d, "build": str(build), "queries": str(qdir), "x": x, "ids": ids, "q": q, "qids": qids}


def exact_top(data, k=10):
    s = data["q"] @ data["x"].T
    out = {}
    for j, qid in enumerate(data["qids"]):
        order = sorted(range(N), key=lambda r: (-s[j, r], data["ids"][r]))[:k]
        out[qid] = [data["ids"][r] for r in order]
    return out


def read_run(path):
    run = {}
    for line in open(path, encoding="utf-8"):
        q, _, doc, rank, score, _ = line.split()
        run.setdefault(q, []).append((doc, int(rank), float(score)))
    return run


@pytest.mark.parametrize("kind", harness.KINDS)
def test_search_at_full_ef_is_exact(data, kind):
    """With ef equal to the number of documents every kind returns the exact
    top 10: flat as it is, the quantized kinds through their float32
    rescoring."""
    d = data["dir"]
    idx = str(d / f"{kind}.index")
    harness.main(["build", "--build", data["build"], "--kind", kind, "--seed", "1", "--threads", "2", "--out", idx])
    summary = json.load(open(idx + ".json"))
    assert summary["rows"] == N and summary["dim"] == DIM and summary["seed"] == 1
    out = d / f"{kind}-search"
    harness.main(["search", "--build", data["build"], "--kind", kind, "--index", idx, "--queries", data["queries"],
                  "--ef", f"10,{N}", "--passes", "3", "--discard", "1", "--out", str(out)])
    want = exact_top(data)
    run = read_run(out / f"ef{N}.run")
    assert set(run) == set(data["qids"])
    for q in data["qids"]:
        assert [doc for doc, _, _ in run[q]] == want[q], (kind, q)
        assert [rank for _, rank, _ in run[q]] == list(range(1, 11))
    times = (out / f"ef{N}.times.tsv").read_text().splitlines()
    assert times[0] == "qid\tpass\tns"
    assert len(times) == 1 + 2 * NQ
    assert {line.split("\t")[1] for line in times[1:]} == {"1", "2"}
    assert all(int(line.split("\t")[2]) > 0 for line in times[1:])
    # cmd/serve -times's records, every pass, the discarded one included.
    recs = [json.loads(line) for line in (out / f"ef{N}.jsonl").read_text().splitlines()]
    assert len(recs) == 3 * NQ
    assert all(list(r) == TIME_FIELDS for r in recs)
    assert {r["pass"] for r in recs} == {0, 1, 2} and {r["config"] for r in recs} == {f"faiss-{kind}-ef{N}"}
    assert all(r["seed"] == 0 and r["total_ns"] > 0 and r["encode_ns"] == 0 for r in recs)
    assert [r["query"] for r in recs[:NQ]] == data["qids"]
    harness.main(["search", "--build", data["build"], "--kind", kind, "--index", idx, "--queries", data["queries"],
                  "--ef", "10", "--passes", "1", "--discard", "0", "--config", "c1", "--seed", "1", "--out", str(d / f"{kind}-cfg")])
    recs = [json.loads(line) for line in (d / f"{kind}-cfg" / "ef10.jsonl").read_text().splitlines()]
    assert {(r["config"], r["seed"]) for r in recs} == {("c1", 1)}
    s = json.load(open(out / "summary.json"))
    assert s["omp_threads"] == 1 and set(s["ef"]) == {"10", str(N)}
    assert len(s["ef"][str(N)]["mean_ms_per_pass"]) == 2
    assert s["affinity_start"]["cpus_allowed_list"]


@pytest.mark.parametrize("kind", harness.KINDS)
def test_seed_sets_levels(data, kind):
    """The levels follow the seed: one thread and the same seed give the same
    file, another seed another, for each kind."""
    d = data["dir"]
    paths = {}
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        paths[name] = str(d / f"seed-{kind}-{name}.index")
        harness.main(["build", "--build", data["build"], "--kind", kind, "--seed", str(seed), "--threads", "1", "--out", paths[name]])
    raw = {k: open(p, "rb").read() for k, p in paths.items()}
    assert raw["a"] == raw["b"]
    assert raw["a"] != raw["c"]


def test_exact_searches_the_stored_vectors(data):
    d = data["dir"]
    idx = str(d / "exact.index")
    harness.main(["build", "--build", data["build"], "--kind", "flat", "--seed", "3", "--threads", "1", "--out", idx])
    harness.main(["exact", "--build", data["build"], "--index", idx, "--queries", data["queries"], "--run", str(d / "exact.run")])
    run = read_run(d / "exact.run")
    want = exact_top(data)
    s = data["q"] @ data["x"].T
    row = {doc: r for r, doc in enumerate(data["ids"])}
    for j, q in enumerate(data["qids"]):
        assert [doc for doc, _, _ in run[q]] == want[q]
        for doc, _, score in run[q]:
            assert abs(score - s[j, row[doc]]) < 1e-5


def test_binary_code_bit_order():
    v = np.array([[1, -1, 0, 2, -3, 4, 5, -6, 7]], dtype="<f4")[:, :8]
    assert harness.binary_code(v).tolist() == [[0b01101001]]


def test_float32_text_reads_back():
    for v in np.random.default_rng(3).standard_normal(1000).astype("<f4"):
        assert np.float32(float(harness.float32_text(v))) == v


def test_search_refuses_bad_passes(data, tmp_path):
    with pytest.raises(SystemExit):
        harness.main(["search", "--build", data["build"], "--kind", "flat", "--index", "x", "--queries", data["queries"],
                      "--ef", "10", "--passes", "2", "--discard", "2", "--out", str(tmp_path / "o")])
