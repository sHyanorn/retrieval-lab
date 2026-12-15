"""Tests of scripts/s4-g1.sh, round G1's job: its plan with PLAN_ONLY=1, and
the job on a tiny NQ with a stand-in for the encoder's Python, a fake
nvidia-smi and the real cmd/agree. The stand-in writes each ID's vector
from the ID alone, so that the CPU reference equals the GPU vectors unless a
test skews them."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
IMAGE = "runpod/base:3.1.0-ubuntu2404@sha256:" + "0" * 64
MINILM, MXBAI, BGE, ARCTIC = MODELS = ("sentence-transformers/all-MiniLM-L6-v2", "mixedbread-ai/mxbai-embed-large-v1",
                                       "BAAI/bge-base-en-v1.5", "Snowflake/snowflake-arctic-embed-m-v1.5")
FILES = ("index", "docid", "queries/index", "queries/docid")
REHEARSAL = ("MODELS", "DEVICE", "LIMIT", "TORCH_INDEX", "G1_PYTHON", "STUDY_SUMS", "PLAN_ONLY", "WORK")
needs_go = pytest.mark.skipif(shutil.which("go") is None, reason="needs Go")

# Stands for the encoder's Python. encode/encode.py logs its call and writes
# a unit vector of 4 dimensions per ID; STUB, a JSON object by model, can
# skew the GPU vectors, reverse the GPU's document order, or make a call
# sleep after writing its PID to STUB_PIDS. Anything else reads its program
# and exits 0.
STUB = """
import json, math, os, struct, sys, time
args = sys.argv[1:]
if not args or args[0] != "encode/encode.py":
    if args and args[0] == "-":
        sys.stdin.read()
    sys.exit(0)
a = dict(zip(args[1::2], args[2::2]))
m, data, out, gpu = a["--model"], a["--data"], a["--out"], a["--device"] != "cpu"
cfg = json.loads(os.environ.get("STUB") or "{}").get(m, {})
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(f"{m} {a['--device']}\\n")
sleep = cfg.get("sleep" if gpu else "ref_sleep")
if sleep:
    with open(os.path.join(os.environ["STUB_PIDS"], m.replace("/", "_") + ("" if gpu else ".ref")), "w") as f:
        f.write(str(os.getpid()))
    time.sleep(sleep)
with open(os.path.join(data, "corpus.jsonl")) as f:
    ids = [json.loads(ln)["_id"] for ln in f if ln.strip()]
if "--limit" in a:
    ids = ids[: int(a["--limit"])]
with open(os.path.join(data, "qrels", "test.tsv")) as f:
    qids = list(dict.fromkeys(ln.split("\\t")[0] for ln in f.read().splitlines()[1:] if ln.strip()))
if gpu and cfg.get("docid"):
    ids = ids[::-1]
skew = cfg.get("skew", 0.0) if gpu else 0.0


def write(d, ids):
    rows = []
    for i in ids:
        v = [math.sin(len(i) * 7 + ord(i[-1]) + j) for j in range(4)]
        v[0] += skew
        n = math.sqrt(sum(x * x for x in v))
        rows += [x / n for x in v]
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "index"), "wb") as f:
        f.write(b"IxFI" + struct.pack("<iqqqBIQ", 4, len(ids), 1 << 20, 1 << 20, 1, 0, 4 * len(ids)))
        f.write(struct.pack(f"<{len(rows)}f", *rows))
    with open(os.path.join(d, "docid"), "w") as f:
        f.write("\\n".join(ids) + "\\n")


write(os.path.join(out, "queries"), qids)
write(out, ids)
print(json.dumps({"model": m, "docs": len(ids), "seconds": 1.0, "resumed_after": 0}))
"""


def slug(m):
    return m.replace("/", "_")


def fake(path, body):
    path.write_text(body)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def world(tmp_path):
    """A volume with a tiny NQ in place, the stand-in, a fake nvidia-smi
    and the study's hashes of the stand-in's unskewed vectors."""
    nq = tmp_path / "vol/s4/data/nq"
    (nq / "qrels").mkdir(parents=True)
    (nq / "corpus.jsonl").write_text("".join(json.dumps({"_id": f"doc{i}", "title": "", "text": "t"}) + "\n"
                                             for i in range(5)))
    (nq / "queries.jsonl").write_text("".join(json.dumps({"_id": f"q{i}", "text": "q"}) + "\n" for i in range(3)))
    (nq / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\n" + "".join(f"q{i}\tdoc{i}\t1\n" for i in range(3)))
    (tmp_path / "vol/s4/data/nq.ok").touch()
    (tmp_path / "bin").mkdir()
    (tmp_path / "pids").mkdir()
    py = fake(tmp_path / "python", f"#!{sys.executable}\n" + STUB)
    gpu(tmp_path, "NVIDIA GeForce RTX 5090")
    sums = []
    for m in MODELS:
        out = tmp_path / "study" / "nq" / slug(m)
        stub(py, tmp_path, m, nq, out)
        p = subprocess.run(["sha256sum"] + [f"nq/{slug(m)}/{f}" for f in FILES], cwd=tmp_path / "study",
                           capture_output=True, text=True, check=True)
        sums += p.stdout.splitlines()
    (tmp_path / "study.sha256").write_text("".join(ln + "\n" for ln in sorted(sums, key=lambda s: s.split()[1])))
    (tmp_path / "stub.log").unlink()
    return tmp_path


def gpu(tmp_path, name):
    fake(tmp_path / "bin/nvidia-smi", f"#!/bin/sh\necho '{name}, 590.48.01, 32607 MiB'\n")


def stub(py, tmp_path, m, nq, out):
    e = dict(os.environ, STUB_LOG=str(tmp_path / "stub.log"))
    subprocess.run([py, "encode/encode.py", "--model", m, "--data", str(nq), "--out", str(out), "--device", "cuda"],
                   cwd=REPO, env=e, check=True, capture_output=True)


def env(tmp_path, stub_cfg=None, **kw):
    e = {k: v for k, v in os.environ.items() if k not in REHEARSAL}
    e.update(S4_RESULTS=str(tmp_path / "vol/s4/G1/results"), WORK=str(tmp_path / "work"), IMAGE=IMAGE,
             G1_PYTHON=str(tmp_path / "python"), STUDY_SUMS=str(tmp_path / "study.sha256"),
             STUB=json.dumps(stub_cfg or {}), STUB_LOG=str(tmp_path / "stub.log"), STUB_PIDS=str(tmp_path / "pids"),
             PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    e.update(kw)
    return e


def job(tmp_path, stub_cfg=None, **kw):
    return subprocess.run(["scripts/s4-g1.sh"], capture_output=True, text=True, cwd=REPO,
                          env=env(tmp_path, stub_cfg, **kw), timeout=300)


def results(tmp_path):
    return tmp_path / "vol/s4/G1/results"


def calls(tmp_path):
    p = tmp_path / "stub.log"
    return p.read_text().splitlines() if p.exists() else []


def g1(tmp_path):
    return json.loads((results(tmp_path) / "g1.json").read_text())


def test_the_plan(tmp_path):
    e = env(tmp_path, PLAN_ONLY="1")
    del e["STUDY_SUMS"], e["G1_PYTHON"]
    p = subprocess.run(["scripts/s4-g1.sh"], capture_output=True, text=True, cwd=REPO, env=e)
    assert p.returncode == 0, p.stdout + p.stderr
    plan = json.loads((results(tmp_path) / "plan.json").read_text())
    assert [x["model"] for x in plan["models"]] == list(MODELS)
    assert [x["step4_seconds"] for x in plan["models"]] == [516.4, 5657.5, 2090.8, 2115.0]
    with open(os.path.join(REPO, "results/step4/attempt-3/vectors.sha256")) as f:
        study = {ln.split()[1]: ln.rstrip("\n") for ln in f}
    assert plan["study"] == [study[f"nq/{slug(m)}/{f}"] for m in MODELS for f in FILES]
    assert plan["image"] == IMAGE and plan["vectors"] == str(tmp_path / "vol/s4/vectors/nq")
    enc = plan["encode"]
    assert enc[enc.index("--device") + 1] == "cuda" and enc[enc.index("--batch") + 1] == "128"
    assert enc[enc.index("--chunk") + 1] == "4096" and "--limit" not in enc
    ref = plan["reference"]
    assert (ref[ref.index("--limit") + 1], ref[ref.index("--chunk") + 1], ref[ref.index("--device") + 1]) == (
        "10000", "100", "cpu")
    assert os.listdir(results(tmp_path)) == ["plan.json"] and not (tmp_path / "work").exists()
    assert not (tmp_path / "vol/s4/vectors").exists()


def test_an_image_without_a_digest_writes_nothing(tmp_path):
    p = job(tmp_path, IMAGE=IMAGE.split("@")[0], PLAN_ONLY="1")
    assert p.returncode == 1 and "IMAGE must be" in p.stdout
    assert not results(tmp_path).exists()


def test_refuses_once_g1_json_exists(world):
    results(world).mkdir(parents=True)
    (results(world) / "g1.json").write_text("{}\n")
    p = job(world)
    assert p.returncode == 1 and "G1 has run on this volume" in p.stdout
    assert os.listdir(results(world)) == ["g1.json"] and calls(world) == []


def test_another_gpu_stops_the_job(world):
    gpu(world, "NVIDIA GeForce RTX 4090")
    p = job(world)
    assert p.returncode == 1 and "not an NVIDIA GeForce RTX 5090" in p.stdout
    assert calls(world) == [] and not (results(world) / "g1.json").exists()


def test_a_failed_tool_exits_1_never_3(world):
    # Only a verdict may exit 3; a command's own 3 is an error.
    fake(world / "bin/nvidia-smi", "#!/bin/sh\nexit 3\n")
    p = job(world)
    assert p.returncode == 1, p.stdout + p.stderr
    assert "g1: nvidia-smi failed" in p.stdout and "g1: FAIL" not in p.stdout
    assert calls(world) == [] and not (results(world) / "g1.json").exists()


@needs_go
def test_all_hashes_equal(world):
    p = job(world)
    assert p.returncode == 0, p.stdout + p.stderr
    assert calls(world) == [f"{m} cuda" for m in MODELS]
    r = g1(world)
    assert (r["pass"], r["all_equal"], r["not_done"], r["reasons"]) == (True, True, [], [])
    assert all(x["agree"] is None and all(f["equal"] for f in x["files"].values()) for x in r["models"].values())
    study = (world / "study.sha256").read_text()
    assert (results(world) / "vectors.sha256").read_text() == study
    assert (world / "vol/s4/vectors/vectors.sha256").read_text() == study
    assert not (results(world) / "reference.sha256").exists() and "g1: pass\n" in p.stdout
    for m in MODELS:
        assert (world / f"vol/s4/vectors/nq/{slug(m)}.json").exists()
        assert json.loads((results(world) / f"encode/{slug(m)}.json").read_text())["model"] == m


@needs_go
def test_kept_models_are_hashed_again(world):
    for m in (MINILM, MXBAI):
        out = world / f"vol/s4/vectors/nq/{slug(m)}"
        stub(str(world / "python"), world, m, world / "vol/s4/data/nq", out)
        (world / f"vol/s4/vectors/nq/{slug(m)}.json").write_text(json.dumps(
            {"model": m, "docs": 5, "seconds": 2.0, "resumed_after": 0}) + "\n")
    (world / "stub.log").unlink()
    p = job(world)
    assert p.returncode == 0, p.stdout + p.stderr
    assert f"g1: {MINILM} kept" in p.stdout and f"g1: {MXBAI} kept" in p.stdout
    assert calls(world) == [f"{BGE} cuda", f"{ARCTIC} cuda"]
    r = g1(world)
    assert r["pass"] and r["all_equal"] and r["models"][MINILM]["seconds"] == 2.0


@needs_go
def test_vectors_that_differ_pass_on_their_cosines(world):
    p = job(world, {MXBAI: {"skew": 1e-6}})
    assert p.returncode == 0, p.stdout + p.stderr
    # The reference runs beside the later models' encodings.
    assert [c for c in calls(world) if c.endswith(" cuda")] == [f"{m} cuda" for m in MODELS]
    assert [c for c in calls(world) if c.endswith(" cpu")] == [f"{MXBAI} cpu"]
    r = g1(world)
    assert (r["pass"], r["all_equal"], r["reasons"]) == (True, False, [])
    x = r["models"][MXBAI]
    assert [x["files"][f]["equal"] for f in FILES] == [False, True, False, True]
    assert x["agree"]["pass"] and x["agree"]["docs"]["Docs"] == 5 and x["agree"]["queries"]["Docs"] == 3
    assert x["agree"]["docs"]["Below9999"] == 0 and x["agree"]["queries"]["Below9999"] == 0
    assert all(r["models"][m]["agree"] is None for m in (MINILM, BGE, ARCTIC))
    assert len((results(world) / "reference.sha256").read_text().splitlines()) == 4
    assert json.loads((results(world) / f"agree/{slug(MXBAI)}.reference.json").read_text())["model"] == MXBAI
    assert (world / "vol/s4/vectors/vectors.sha256").read_text() == (results(world) / "vectors.sha256").read_text()
    assert f"g1: {MXBAI} cosines: documents min" in p.stdout and ", pass\n" in p.stdout
    assert "with vector files that differ" in p.stdout
    assert (world / f"vol/s4/G1/reference/{slug(MXBAI)}/index").exists()


@needs_go
def test_failed_cosines_stop_the_job(world):
    # MiniLM's reference ends after the check before mxbai and before mxbai's
    # encoding does, so that the check before BGE-base finds it.
    p = job(world, {MINILM: {"skew": 0.5, "ref_sleep": 1}, MXBAI: {"sleep": 5}})
    assert p.returncode == 3, p.stdout + p.stderr
    assert sorted(calls(world)) == sorted([f"{MINILM} cuda", f"{MINILM} cpu", f"{MXBAI} cuda"])
    r = g1(world)
    assert not r["pass"] and r["not_done"] == [BGE, ARCTIC]
    assert r["reasons"][0].startswith(f"{MINILM}: cosines below 0.9999")
    assert not r["models"][MINILM]["agree"]["pass"] and r["models"][MXBAI]["agree"] is None
    assert "g1: FAIL: " in p.stdout and not (world / "vol/s4/vectors/vectors.sha256").exists()


@needs_go
@pytest.mark.parametrize("n", [1, 4])
def test_a_docid_that_differs_stops_the_job_at_once(world, n):
    # On the first model the job stops there; on the last, every model is
    # done, and a FAIL still leaves no vectors.sha256 on the volume.
    m = MODELS[n - 1]
    p = job(world, {m: {"docid": True}})
    assert p.returncode == 3, p.stdout + p.stderr
    assert calls(world) == [f"{x} cuda" for x in MODELS[:n]]
    r = g1(world)
    assert not r["pass"] and r["not_done"] == list(MODELS[n:])
    assert r["reasons"][0] == f"{m}: docid differs from the study's"
    assert [r["models"][m]["files"][f]["equal"] for f in FILES] == [False, False, True, True]
    assert len((results(world) / "vectors.sha256").read_text().splitlines()) == 4 * n
    assert not (world / "vol/s4/vectors/vectors.sha256").exists()


def alive(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            return "\nState:\tZ" not in f.read()
    except FileNotFoundError:
        return False


def sleepers():
    """The PIDs of the sleep 600 processes, the progress lines' waits."""
    out = set()
    for d in os.listdir("/proc"):
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                if f.read() == b"sleep\x00600\x00":
                    out.add(d)
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            pass
    return out


@needs_go
def test_term_stops_the_background_work(world):
    before = sleepers()
    with open(world / "out.log", "w") as log:
        p = subprocess.Popen(["scripts/s4-g1.sh"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                             env=env(world, {MINILM: {"skew": 1e-6, "ref_sleep": 300}, MXBAI: {"sleep": 300}}))
        pids = [world / f"pids/{slug(MINILM)}.ref", world / f"pids/{slug(MXBAI)}"]
        end = time.monotonic() + 120
        while not all(f.exists() and f.read_text() for f in pids) and p.poll() is None and time.monotonic() < end:
            time.sleep(0.2)
        assert p.poll() is None, (world / "out.log").read_text()
        ticking = sleepers() - before
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == 143
    time.sleep(0.5)
    assert ticking and not (sleepers() & ticking)
    assert not any(alive(int(f.read_text())) for f in pids)
    assert "g1: stopped by a signal" in (world / "out.log").read_text()
    assert not (results(world) / "g1.json").exists()
