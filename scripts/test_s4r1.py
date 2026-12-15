"""Tests of scripts/s4-r1.sh, round R1's job: its plan with PLAN_ONLY=1, its
guards, and the job with stand-ins for make, the commands in bin/ and the
installs: the check of G1's vectors, criterion 4, the batching of
cmd/selection's "need" lines into timings-only plans of cmd/drive, the round's
plan written from the selection files, its statuses and a signal. The
round's plan and a timings plan are also checked by the real cmd/drive."""

import gzip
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
PRICE = {"read_at": "2026-12-15T00:56:13Z", "types": {
    "cpu3g": {"usd_per_vcpu_hour": 0.04, "memory_gb_per_vcpu": 4},
    "cpu3c": {"usd_per_vcpu_hour": 0.03, "memory_gb_per_vcpu": 2},
    "cpu3m": {"usd_per_vcpu_hour": 0.055, "memory_gb_per_vcpu": 8}}}
MINILM, BGE, ARCTIC, MXBAI = MODELS = ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5",
                                       "Snowflake/snowflake-arctic-embed-m-v1.5", "mixedbread-ai/mxbai-embed-large-v1")
ROUND_ORDER = [m.replace("/", "_") + "-e2e" for m in (BGE, ARCTIC, MXBAI, MINILM)] + [
    m.replace("/", "_") + "-dense-" + c for m in (BGE, ARCTIC, MXBAI, MINILM) for c in ("float32", "int8", "binary")]
REHEARSAL = ("MODELS", "SERVER_CPUS", "LOAD_CPUS", "HEADROOM_RATES", "LOAD_ARGS", "PLAN_ONLY", "WORK", "S4_DEADLINE")
DEADLINE = 1_800_000_000
needs_go = pytest.mark.skipif(shutil.which("go") is None, reason="needs Go")


def slug(m):
    return m.replace("/", "_")


# Stand-ins for the commands in bin/, one Python program by its name. Each
# logs its arguments to CALLS, one JSON line per call.
BIN = r'''
import json, os, signal, sys, time
name, args = os.path.basename(sys.argv[0]), sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps([name] + args) + "\n")
a = {k.lstrip("-"): v for k, v in zip(args, args[1:] + [""]) if k.startswith("-")}
fake = json.loads(os.environ.get("FAKE") or "{}")


def dump(path, v):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(v, f)


if name == "probe":
    if args[0] == "machine":
        print(json.dumps({"machine": {"cgroup": {"cpuset": "0-3"}, "cpus": [0, 1, 2, 3]},
                          "assignment": {"server": [0], "load": [1, 2], "probe": 3}}))
    else:
        i = args.index("--")
        os.execv(args[i + 1], args[i + 1:])
elif name == "serve":
    for k in ("write-queries",):
        if k in a:
            os.makedirs(a[k], exist_ok=True)
            open(os.path.join(a[k], "index"), "w").write(a["model"] + a["encoder"])
    if "run" in a:
        open(a["run"], "w").write("run of " + " ".join(args) + "\n")
elif name == "agree":
    s = os.path.basename(os.path.dirname(a["ref"]))
    rc = fake.get("agree", {}).get(s, 0)
    print(json.dumps({"Docs": 3, "Min": 0.99 if rc == 1 else 0.99999, "Below9999": 1 if rc == 1 else 0}))
    sys.exit(rc)
elif name == "build":
    if fake.get("build"):
        sys.exit(fake["build"])
    os.makedirs(a["out"])
    open(os.path.join(a["out"], "graph-1"), "w").write(a["model"])
    os.system(f"cd {a['out']} && sha256sum graph-1 > SHA256SUMS")
    print(json.dumps({"model": a["model"], "graphs": [{"seed": 1, "seconds": 1.0}]}))
elif name == "grid":
    os.makedirs(a["out"], exist_ok=True)
    enc = a.get("encoder", "float32")
    open(os.path.join(a["out"], "reference.tsv"), "w").write("ref\n")
    for code in ("float32", "int8", "binary"):
        for seed in (1, 2, 3):
            open(os.path.join(a["out"], f"{enc}-{code}-{seed}.tsv"), "w").write(f"grid {enc} {code} {seed}\n" * 50)
elif name == "selection":
    # Dense: one finalist, then its own timing; binary has none. Hybrid:
    # the float32 encoder's finalists; end to end both encoders', then
    # each encoder's winner from the text.
    t, code, times = a["tier"], a.get("code", ""), a["times"]
    fin = {"float32": ["float32-float32-ef100-d100-b1000", "float32-int8-ef200-d1000-b100"],
           "int8": ["int8-float32-ef100-d100-b1000", "int8-binary-ef400-d100-b1000"]}
    have = lambda c, text: os.path.exists(os.path.join(times, c + (".text" if text else "") + ".jsonl"))
    if t == "dense":
        if code == "binary":
            dump(a["out"], {"model": a["model"], "tier": t, "code": code, "finalists": [], "none": True})
            sys.exit(0)
        sel = [f"float32-{code}-ef{100 if code == 'float32' else 20}"]
        cands, text = sel, False
    elif t == "hybrid":
        cands, text, sel = fin["float32"], False, [fin["float32"][1]]
    else:
        cands, text = fin["float32"] + fin["int8"], False
        sel = [fin["int8"][0]]
    need = [c for c in cands if not have(c, False)]
    if not need and t == "e2e":
        need, text = [c for c in (fin["float32"][0], fin["int8"][0]) if not have(c, True)], True
    if not need and t == "dense" and not have(sel[0], False):
        need = sel
    if need:
        for c in need:
            print(f"need {c} {'text' if text else 'vector'}")
        sys.exit(3)
    dump(a["out"], {"model": a["model"], "tier": t, "code": code, "selected": {"config": sel[0]},
                    "mean_ns": 2000000, "p99_ns": 5000000})
elif name == "drive":
    plan = json.load(open(a["plan"]))
    os.makedirs(plan["out"])
    for t in plan["timings"]:
        d = os.path.join(plan["out"], "timings", t["name"])
        os.makedirs(d)
        times = [x.replace("{dir}", d) for x in t["serve"]][t["serve"].index("-times") + 1]
        open(times, "w").write(json.dumps({"config": t["name"], "pass": 0}) + "\n")
    if plan["configs"]:
        def stop(sig, frame):
            time.sleep(1)
            dump(os.path.join(plan["out"], "round.json"), {"stopped": "signal"})
            sys.exit(143)
        signal.signal(signal.SIGTERM, stop)
        if fake.get("drive_sleep"):
            open(os.environ["CALLS"] + ".drive", "w").write(str(os.getpid()))
            time.sleep(fake["drive_sleep"])
        dump(os.path.join(plan["out"], "round.json"), {"outcomes": []})
        sys.exit(fake.get("drive", 0))
elif name == "stub":
    os.makedirs(a["write"])
'''


def fake(path, body):
    path.write_text(body)
    path.chmod(0o755)


@pytest.fixture
def world(tmp_path):
    """A copy of the job in a stand-in repository, the stand-ins in its
    bin/, a volume with NQ and G1's vectors of the four models, and a
    vectors.sha256 of them."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "encode").mkdir()
    shutil.copy(os.path.join(REPO, "scripts/s4-r1.sh"), repo / "scripts")
    (repo / "encode/quantize-requirements.txt").write_text("onnx==1.23.2\n")
    (repo / "Makefile").write_text("build:\n\t@true\n")
    # The installs log their call and write the eight serving encoders.
    onnx = ("all-MiniLM-L6-v2/model.onnx all-MiniLM-L6-v2/model_int8.onnx bge-base-en-v1.5-optimized.onnx "
            "bge-base-en-v1.5-optimized-int8.onnx snowflake-arctic-embed-m-v1.5/model.onnx "
            "snowflake-arctic-embed-m-v1.5/model_int8.onnx mxbai-embed-large-v1/model.onnx "
            "mxbai-embed-large-v1/model_quantized.onnx")
    for s in ("dense.sh", "int8.sh"):
        fake(repo / "scripts" / s, f"""#!/bin/sh
echo "$0 $*" >>"$CALLS"
mkdir -p "$1" && cd "$1" && for f in {onnx}; do mkdir -p "$(dirname "$f")" && echo "$f" >"$f"; done
""")
    (repo / "bin").mkdir()
    for b in ("probe", "serve", "agree", "build", "grid", "selection", "drive", "stub"):
        fake(repo / "bin" / b, f"#!{sys.executable}\n" + BIN)
    uv = tmp_path / "tools/uv-0.11.32/uv-x86_64-unknown-linux-gnu/uv"
    uv.parent.mkdir(parents=True)
    fake(uv, "#!/bin/sh\necho \"uv $*\" >>\"$CALLS\"\n")
    vol = tmp_path / "vol"
    nq = vol / "s4/data/nq"
    nq.mkdir(parents=True)
    (nq / "corpus.jsonl").write_text("{}\n")
    (vol / "s4/data/nq.ok").touch()
    lines = []
    for m in MODELS:
        d = vol / "s4/vectors/nq" / slug(m)
        (d / "queries").mkdir(parents=True)
        for f in ("index", "docid", "queries/index", "queries/docid"):
            (d / f).write_text(m + f)
    p = subprocess.run("sha256sum nq/*/index nq/*/docid nq/*/queries/index nq/*/queries/docid", shell=True,
                       cwd=vol / "s4/vectors", capture_output=True, text=True, check=True)
    (vol / "s4/vectors/vectors.sha256").write_text(p.stdout)
    return tmp_path


def env(world, fake_cfg=None, **kw):
    e = {k: v for k, v in os.environ.items() if k not in REHEARSAL}
    e.update(S4_RESULTS=str(world / "vol/s4/R1/results"), S4_TOOLS=str(world / "tools"), S4_DEADLINE=str(DEADLINE),
             WORK=str(world / "work"), IMAGE=IMAGE, PRICE=json.dumps(PRICE), CALLS=str(world / "calls"),
             FAKE=json.dumps(fake_cfg or {}))
    e.update(kw)
    return e


def job(world, fake_cfg=None, **kw):
    return subprocess.run([str(world / "repo/scripts/s4-r1.sh")], capture_output=True, text=True,
                          env=env(world, fake_cfg, **kw), timeout=300)


def results(world):
    return world / "vol/s4/R1/results"


def calls(world, name=None):
    p = world / "calls"
    if not p.exists():
        return []
    out = [json.loads(ln) for ln in p.read_text().splitlines() if ln.startswith("[")]
    return [c for c in out if name is None or c[0] == name]


def steps(world):
    return [ln.split("\t") for ln in (results(world) / "steps.tsv").read_text().splitlines()]


def test_the_plan(tmp_path):
    e = env(tmp_path, PLAN_ONLY="1")
    del e["S4_DEADLINE"], e["S4_TOOLS"]
    p = subprocess.run(["scripts/s4-r1.sh"], capture_output=True, text=True, cwd=REPO, env=e)
    assert p.returncode == 0, p.stdout + p.stderr
    r = tmp_path / "vol/s4/R1/results"
    assert json.loads((r / "price.json").read_text()) == PRICE
    plan = json.loads((r / "plan.json").read_text())
    assert [x["model"] for x in plan["models"]] == list(MODELS)
    assert plan["round_order"] == ROUND_ORDER and plan["groups"] == {"a": "dense", "d": "e2e"}
    assert (plan["server_cpus"], plan["load_cpus"], plan["deadline"], plan["rehearsal"]) == (8, 8, None, {})
    assert plan["inputs"]["vectors_sha256"] == str(tmp_path / "vol/s4/vectors/vectors.sha256")
    assert plan["timing"] == ["-seed", "1", "-half", "A", "-passes", "5"] and plan["image"] == IMAGE
    assert sorted(os.listdir(r)) == ["plan.json", "price.json"] and not (tmp_path / "work").exists()


def test_the_rehearsal_knobs_are_recorded(tmp_path):
    p = subprocess.run(["scripts/s4-r1.sh"], capture_output=True, text=True, cwd=REPO,
                       env=env(tmp_path, PLAN_ONLY="1", MODELS=f"{MINILM} {BGE}", SERVER_CPUS="1", LOAD_ARGS="-warmup 2s"))
    assert p.returncode == 0, p.stdout + p.stderr
    plan = json.loads((tmp_path / "vol/s4/R1/results/plan.json").read_text())
    assert plan["round_order"] == [slug(BGE) + "-e2e", slug(MINILM) + "-e2e"] + [
        f"{slug(m)}-dense-{c}" for m in (BGE, MINILM) for c in ("float32", "int8", "binary")]
    assert plan["rehearsal"] == {"MODELS": f"{MINILM} {BGE}", "SERVER_CPUS": "1", "LOAD_ARGS": "-warmup 2s"}
    assert plan["server_cpus"] == 1 and plan["deadline"] == DEADLINE


@pytest.mark.parametrize("kw,msg", [
    ({"IMAGE": IMAGE.split("@")[0]}, "IMAGE must be"),
    ({"PRICE": json.dumps({"read_at": "x", "types": {}})}, "PRICE needs"),
    ({"MODELS": "BAAI/bge-large-en-v1.5"}, "not one of the four models"),
])
def test_bad_settings_write_nothing(tmp_path, kw, msg):
    p = subprocess.run(["scripts/s4-r1.sh"], capture_output=True, text=True, cwd=REPO, env=env(tmp_path, **kw))
    assert p.returncode == 1 and msg in p.stdout + p.stderr
    r = tmp_path / "vol/s4/R1/results"
    assert not (r / "plan.json").exists() and not (r / "price.json").exists()


@pytest.mark.parametrize("existing", ["plan.json", "steps.tsv", "drive"])
def test_refuses_to_run_over_results(world, existing):
    results(world).mkdir(parents=True)
    (results(world) / existing).mkdir() if existing == "drive" else (results(world) / existing).write_text("x")
    p = job(world)
    assert p.returncode == 1 and "R1 has run on this volume" in p.stdout
    assert calls(world) == [] and sorted(os.listdir(results(world))) == [existing]


def test_refuses_over_builds_on_the_volume(world):
    (world / "vol/s4/R1/build").mkdir(parents=True)
    p = job(world)
    assert p.returncode == 1 and "R1 has run on this volume" in p.stdout and calls(world) == []


def test_without_g1s_pass_exits_1_at_once(world):
    (world / "vol/s4/vectors/vectors.sha256").unlink()
    p = job(world)
    assert p.returncode == 1 and "G1 has not passed" in p.stdout
    assert calls(world) == [] and sorted(os.listdir(results(world))) == ["plan.json", "price.json"]


def test_vectors_that_differ_from_g1s_exit_1(world):
    (world / "vol/s4/vectors/nq" / slug(ARCTIC) / "index").write_text("other")
    p = job(world)
    assert p.returncode == 1, p.stdout + p.stderr
    assert "copying or checking G1's vectors failed" in p.stdout
    assert calls(world, "build") == [] and steps(world)[-1][0] == "inputs" and steps(world)[-1][3] == "1"


def test_criterion_4_fails_with_status_3_before_any_build(world):
    p = job(world, {"agree": {slug(MXBAI): 1}})
    assert p.returncode == 3, p.stdout + p.stderr
    assert f"r1: criterion 4 fails: {MXBAI} at " in p.stdout
    assert calls(world, "build") == [] and calls(world, "grid") == []
    assert sorted(os.listdir(results(world) / "agree")) == sorted(slug(m) + ".json" for m in MODELS)
    assert json.loads((results(world) / "agree" / (slug(MXBAI) + ".json")).read_text())["Below9999"] == 1
    # The query vectors of both encoders and the installs are kept.
    assert len([c for c in calls(world, "serve") if "-write-queries" in c]) == 8
    q = world / "vol/s4/R1/work/queries"
    assert sorted(str(d.relative_to(q)) for d in q.glob("*/*") if d.is_dir()) == sorted(
        f"{slug(m)}/{e}" for m in MODELS for e in ("float32", "int8"))
    assert [s[0] for s in steps(world)] == ["make build", "vCPUs", "inputs", "assets", "query vectors", "criterion 4"]
    assert steps(world)[-1][3] == "3"
    assert (results(world) / "installs/status.tsv").read_text() == "dense\t0\nserving\t0\nquantize-env\t0\nint8\t0\n"


def test_an_error_of_agree_is_1_not_3(world):
    p = job(world, {"agree": {slug(BGE): 2}})
    assert p.returncode == 1 and "cmd/agree on BAAI/bge-base-en-v1.5 exited with 2" in p.stdout


def test_a_failed_command_exits_1_never_its_status(world):
    p = job(world, {"build": 3})
    assert p.returncode == 1, p.stdout + p.stderr
    assert "cmd/build of sentence-transformers/all-MiniLM-L6-v2 failed" in p.stdout
    assert steps(world)[-1][:1] == [f"build {MINILM}"] and steps(world)[-1][3] == "1"


def drive_plans(world):
    d = results(world) / "drive"
    return {p[: -len(".plan.json")]: json.loads((d / p).read_text()) for p in os.listdir(d) if p.endswith(".plan.json")}


def test_the_job(world):
    p = job(world)
    assert p.returncode == 0, p.stdout + p.stderr
    r = results(world)
    # Inputs on the container disk, the builds on the volume, checked.
    assert (world / "work/r1/nq/corpus.jsonl").exists()
    for m in MODELS:
        assert (world / "vol/s4/R1/build" / slug(m) / "SHA256SUMS").exists()
        assert (r / "build" / (slug(m) + ".sha256")).exists()
        assert len(os.listdir(r / "grid" / slug(m))) == 19
    with gzip.open(r / "grid" / slug(BGE) / "int8-binary-3.tsv.gz", "rt") as f:
        assert f.read() == "grid int8 binary 3\n" * 50
    # Builds one at a time with 8 workers, then the grids, float32 first.
    order = [c[0] for c in calls(world) if c[0] in ("build", "grid", "drive")]
    assert order[:4] == ["build"] * 4 and order[4:12] == ["grid"] * 8 and set(order[12:]) == {"drive"}
    assert all(c[c.index("-workers") + 1] == "8" and c[c.index("-seeds") + 1] == "1,2,3" for c in calls(world, "build"))
    grids = calls(world, "grid")
    assert ["-encoder" in c for c in grids] == [False, True] * 4
    # Each model's timings: pass 1 its finalists with the vector given and the
    # dense tiers' selected configurations, each once; pass 2 the two
    # end-to-end winners from the text.
    plans = drive_plans(world)
    s = slug(BGE)
    t1, t2 = plans[f"r1-t-{s}-1"], plans[f"r1-t-{s}-2"]
    assert f"r1-t-{s}-3" not in plans and t1["configs"] == [] and "deadline" not in t1
    assert [t["name"] for t in t1["timings"]] == ["float32-float32-ef100", "float32-int8-ef20",
                                                  "float32-float32-ef100-d100-b1000", "float32-int8-ef200-d1000-b100",
                                                  "int8-float32-ef100-d100-b1000", "int8-binary-ef400-d100-b1000"]
    assert [t["name"] for t in t2["timings"]] == ["float32-float32-ef100-d100-b1000.text", "int8-float32-ef100-d100-b1000.text"]
    dense, hybrid, e2e_int8 = t1["timings"][1]["serve"], t1["timings"][3]["serve"], t1["timings"][4]["serve"]
    w = str(world / "work/r1")
    assert dense[dense.index("-mode") + 1] == "dense" and dense[dense.index("-dense-depth") + 1] == "20"
    assert "-bm25-depth" not in dense
    assert dense[dense.index("-queries") + 1] == f"{w}/queries/{s}/float32" and "-no-encoder" in dense
    assert hybrid[hybrid.index("-mode") + 1] == "hybrid" and hybrid[hybrid.index("-dense-depth") + 1] == "1000"
    assert e2e_int8[e2e_int8.index("-queries") + 1] == f"{w}/queries/{s}/int8"
    assert e2e_int8[e2e_int8.index("-encoder") + 1] == "int8"
    text = t2["timings"][1]["serve"]
    assert "-queries" not in text and text[text.index("-assets") + 1] == f"{w}/dense" and "-ort" in text
    for args in (dense, text):
        for k, v in (("-seed", "1"), ("-half", "A"), ("-passes", "5"), ("-times", "{dir}/times.jsonl"), ("-dir", f"{w}/build/{s}")):
            assert args[args.index(k) + 1] == v
    # The times kept gzipped under S4_RESULTS, raw on the container disk.
    out = r / f"drive/r1-t-{s}-2/timings/int8-float32-ef100-d100-b1000.text"
    assert sorted(os.listdir(out)) == ["times.jsonl.gz"]
    assert (world / f"work/r1/times/{s}/int8-float32-ef100-d100-b1000.text.jsonl").exists()
    # The selections; dense binary has none.
    assert sorted(os.listdir(r / "sel")) == sorted(f"{slug(m)}-{t}.json" for m in MODELS for t in
                                                   ("dense-float32", "dense-int8", "dense-binary", "hybrid", "e2e"))
    # The round's plan, from the selection files, in D064's order.
    plan = plans["r1"]
    names = [c["name"] for c in plan["configs"]]
    assert names == [n for n in ROUND_ORDER if not n.endswith("binary")]
    assert f"r1: {slug(BGE)}-dense-binary: the selection has no configuration; not in the round" in p.stdout
    assert plan["deadline"] == DEADLINE and plan["timings"] == [] and plan["out"] == str(r / "drive/r1")
    assert plan["headroom"]["load_cpus"] == [8] and plan["headroom"]["rates"] == []
    assert len({c["addr"] for c in plan["configs"]}) == 12
    e2e, d8 = plan["configs"][0], plan["configs"][5]
    assert (e2e["groups"], e2e["slo_ms"], d8["groups"], d8["slo_ms"]) == (["d"], 100, ["a"], 10)
    assert e2e["files"] == [f"{w}/build/{s}", f"{w}/dense/bge-base-en-v1.5-optimized-int8.onnx"]
    assert d8["files"] == [f"{w}/build/{s}"] and d8["selection"] == str(r / f"sel/{s}-dense-int8.json")
    assert e2e["serve"][e2e["serve"].index("-encoder") + 1] == "int8" and "-ort" in e2e["serve"]
    assert "-queries" not in e2e["load"] and e2e["load"][e2e["load"].index("-mode") + 1] == "hybrid"
    assert d8["load"][d8["load"].index("-queries") + 1] == f"{w}/queries/{s}/float32" and "-no-encoder" in d8["serve"]
    assert e2e["load"][e2e["load"].index("-expect") + 1] == str(world / f"vol/s4/R1/work/expect/{s}-e2e.run")
    # The in-process runs, one per configuration, and work.sha256 of the
    # volume's query vectors and runs.
    runs = [c for c in calls(world, "serve") if "-run" in c]
    assert len(runs) == 12 and all("-addr" not in c for c in runs)
    work = (r / "work.sha256").read_text().splitlines()
    assert len(work) == 12 + 8 and all(ln.split()[1].startswith("work/") for ln in work)
    assert [st[0] for st in steps(world)][-4:] == ["expected runs", "warm", "round", "done"]
    assert all(st[3] == "0" for st in steps(world)) and len(steps(world)) == 6 + 4 + 1 + 8 + 1 + 4 * 5 + 4
    # cmd/drive runs on the probes' vCPU, the grids and query vectors on the others.
    probes = [c for c in calls(world, "probe") if c[1] == "exec"]
    assert all(c[3] == "3" for c in probes if "drive" in c[5]) and all(c[3] == "0,1,2" for c in probes if c[5].endswith("grid"))


@pytest.mark.parametrize("status,want", [(4, 4), (5, 5), (3, 1), (2, 1)])
def test_the_rounds_status(world, status, want):
    p = job(world, {"drive": status})
    assert p.returncode == want, p.stdout + p.stderr
    assert steps(world)[-1][3] == str(want)


def test_term_lets_drive_write_its_round(world):
    with open(world / "out.log", "w") as log:
        p = subprocess.Popen([str(world / "repo/scripts/s4-r1.sh")], stdout=log, stderr=subprocess.STDOUT,
                             env=env(world, {"drive_sleep": 300}))
        pid = world / "calls.drive"
        end = time.monotonic() + 120
        while not (pid.exists() and pid.read_text()) and p.poll() is None and time.monotonic() < end:
            time.sleep(0.2)
        assert p.poll() is None, (world / "out.log").read_text()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=60) == 143
    # The stand-in takes a second to write round.json after its SIGTERM.
    assert json.loads((results(world) / "drive/r1/round.json").read_text()) == {"stopped": "signal"}
    assert "r1: stopped by a signal" in (world / "out.log").read_text()
    assert steps(world)[-1][0] == "round" and steps(world)[-1][3] == "143"


@needs_go
def test_drive_accepts_the_plans(world, tmp_path):
    assert job(world).returncode == 0
    drive = tmp_path / "drive"
    subprocess.run(["go", "build", "-o", str(drive), "./cmd/drive"], cwd=REPO, check=True)
    for name in ("r1", f"r1-t-{slug(MXBAI)}-1"):
        path = results(world) / f"drive/{name}.plan.json"
        plan = json.loads(path.read_text())
        # An out directory whose parent is missing stops drive right after
        # it has read and checked the plan, the selection files included.
        plan["out"] = str(tmp_path / "absent/r1")
        path.write_text(json.dumps(plan))
        p = subprocess.run([str(drive), "-plan", str(path)], capture_output=True, text=True)
        assert (p.returncode, p.stderr) == (1, f"drive: mkdir {plan['out']}: no such file or directory\n")
