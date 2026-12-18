"""Tests of scripts/s4-m9.sh, round M9's job: its plan with PLAN_ONLY=1, and
the job with stand-ins for make, the fetches and the commands in bin/: the
order and arguments of its steps and passes, the vCPU of the passes on one,
m9.json's dollars, and its statuses."""

import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
IMAGE = "runpod/base:3.1.0-ubuntu2404@sha256:" + "0" * 64
PRICE = {"read_at": "2026-12-18T00:00:00Z", "types": {
    "cpu3g": {"usd_per_vcpu_hour": 0.04, "memory_gb_per_vcpu": 4},
    "cpu3c": {"usd_per_vcpu_hour": 0.03, "memory_gb_per_vcpu": 2},
    "cpu3m": {"usd_per_vcpu_hour": 0.055, "memory_gb_per_vcpu": 8}}}
PASSES = ["minilm-all", "gte-all", "minilm-one", "gte-one"]
REHEARSAL = ("QUERIES", "QUERIES_ONE", "PASSES", "PLAN_ONLY", "WORK", "S4_DEADLINE")

# Stand-ins for the commands in bin/, one Python program by its name. Each
# logs its arguments to CALLS, one JSON line per call. The pod's vCPUs are 2
# to 5; 3 and 5 are the one pair of SMT siblings both in it, unless FAKE gives
# other siblings. FAKE also gives the passes' steal, throttling and swap.
BIN = r'''
import json, os, sys
name, args = os.path.basename(sys.argv[0]), sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps([name] + args) + "\n")
a = {k.lstrip("-"): v for k, v in zip(args, args[1:] + [""]) if k.startswith("-")}
fake = json.loads(os.environ.get("FAKE") or "{}")
if name == "probe":
    if args[0] == "machine":
        sib = fake.get("siblings") or {"2": "2,10", "3": "3,5", "4": "4", "5": "3,5"}
        print(json.dumps({"machine": {"cpus": [2, 3, 4, 5], "thread_siblings": sib},
                          "assignment_error": "probe: 4 vCPUs, want at least 17"}))
    else:
        i = args.index("--")
        os.execv(args[i + 1], args[i + 1:] + ["-cpus-given", a["cpus"]])
elif name == "fuse":
    open(a["rrf"], "w").write("hybrid\n")
elif name == "rerank":
    open(a["time"], "w").write("qid\tk\ttokens\tns\tworker\tstart_ns\n")
    print(json.dumps({"model": a["model"], "queries": 7, "threads": int(a["threads"]), "cpus": a["cpus-given"],
                      "steal": fake.get("steal", 0.0), "throttle_before": {"nr_throttled": 0},
                      "throttle_after": {"nr_throttled": fake.get("throttled", 0)}, "swap_used_kb": fake.get("swap", [0, 0]),
                      "peak_rss_kb": 3 * 2**20, "check": {"passes": fake.get("rerank") != 3},
                      "depths": [{"k": int(k), "tokens_mean": 100.0, "mean_s": 2.0, "p50_s": 1.5, "p99_s": 4.0,
                                  "queries_per_s": int(a["threads"]) / 2.0} for k in a["first"].split("@")[1].split(",")]}))
    sys.exit(fake.get("rerank", 0))
'''


def fake(path, body):
    path.write_text(body)
    path.chmod(0o755)


@pytest.fixture
def world(tmp_path):
    """A copy of the job in a stand-in repository, with the stand-ins in its
    bin/ and scripts/ and the hybrid's SHA-256 of the stand-in fuse's run."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "results/rerank").mkdir(parents=True)
    shutil.copy(os.path.join(REPO, "scripts/s4-m9.sh"), repo / "scripts")
    (repo / "Makefile").write_text("build:\n\t@echo '[\"make\", \"build\"]' >>\"$$CALLS\"\n")
    for s in ("data.sh", "step5-runs.sh", "rerank.sh"):
        fake(repo / "scripts" / s, f'#!/bin/sh\nprintf \'["{s}", "%s"]\\n\' "$*" >>"$CALLS"\n')
    p = subprocess.run("printf 'hybrid\\n' | sha256sum", shell=True, capture_output=True, text=True, check=True)
    (repo / "results/rerank/hybrid.sha256").write_text(p.stdout.split()[0] + "  nq.hybrid.run\n")
    (repo / "bin").mkdir()
    for b in ("probe", "fuse", "rerank"):
        fake(repo / "bin" / b, f"#!{sys.executable}\n" + BIN)
    return tmp_path


def env(world, fake_cfg=None, **kw):
    e = {k: v for k, v in os.environ.items() if k not in REHEARSAL}
    e.update(S4_RESULTS=str(world / "vol/s4/M9/results"), S4_DEADLINE="1800000000", WORK=str(world / "work"),
             IMAGE=IMAGE, PRICE=json.dumps(PRICE), CALLS=str(world / "calls"), FAKE=json.dumps(fake_cfg or {}))
    e.update(kw)
    return e


def job(world, fake_cfg=None, **kw):
    return subprocess.run([str(world / "repo/scripts/s4-m9.sh")], capture_output=True, text=True,
                          env=env(world, fake_cfg, **kw), timeout=120)


def calls(world):
    return [json.loads(ln) for ln in (world / "calls").read_text().splitlines()]


def results(world):
    return world / "vol/s4/M9/results"


def test_the_plan(tmp_path):
    p = subprocess.run(["scripts/s4-m9.sh"], capture_output=True, text=True, cwd=REPO, env=env(tmp_path, PLAN_ONLY="1"))
    assert p.returncode == 0, p.stdout + p.stderr
    r = tmp_path / "vol/s4/M9/results"
    assert json.loads((r / "price.json").read_text()) == PRICE
    plan = json.loads((r / "plan.json").read_text())
    assert [(x["name"], x["depths"], x["queries"]) for x in plan["passes"]] == [
        ("minilm-all", "10,20,50,100", 0), ("gte-all", "20", 0), ("minilm-one", "10,20,50,100", 500), ("gte-one", "20", 500)]
    assert (plan["round"], plan["image"], plan["deadline"], plan["rehearsal"]) == ("M9", IMAGE, 1800000000, {})
    assert sorted(os.listdir(r)) == ["plan.json", "price.json"] and not (tmp_path / "work").exists()


@pytest.mark.parametrize("kw", [{"PRICE": json.dumps({"read_at": "x", "types": {"cpu3g": PRICE["types"]["cpu3g"]}})},
                                {"IMAGE": "runpod/base:3.1.0"}, {"PASSES": "minilm-all gte-two"}])
def test_bad_settings_write_nothing(tmp_path, kw):
    p = subprocess.run(["scripts/s4-m9.sh"], capture_output=True, text=True, cwd=REPO, env=env(tmp_path, PLAN_ONLY="1", **kw))
    assert p.returncode == 1 and not (tmp_path / "vol/s4/M9/results/plan.json").exists()


def test_the_job(world):
    p = job(world)
    assert p.returncode == 0, p.stdout + p.stderr
    w = str(world / "work/m9")
    c = calls(world)
    assert c[:6] == [["make", "build"], ["probe", "machine"], ["data.sh", f"{w} nq"], ["step5-runs.sh", f"{w}/step5 nq"],
                     ["fuse", "-bm25", f"{w}/step5/runs/bm25/nq.run", "-bge", f"{w}/step5/runs/BAAI_bge-base-en-v1.5/nq.run",
                      "-rrf", f"{w}/nq.hybrid.run", "-norm", "/dev/null"], ["rerank.sh", f"{w}/rerank"]]
    reranks = [x for x in c if x[0] == "rerank"]
    got = [(x[x.index("-cpus-given") + 1], x[x.index("-threads") + 1], x[x.index("-queries") + 1],
            x[x.index("-first") + 1].split("@")[1], x[x.index("-check") + 1]) for x in reranks]
    assert got == [("2,3,4,5", "4", "0", "10,20,50,100", "results/rerank/perquery"),
                   ("2,3,4,5", "4", "0", "20", "results/rerank/perquery"),
                   ("3", "1", "500", "10,20,50,100", "results/rerank/perquery"),
                   ("3", "1", "500", "20", "results/rerank/perquery")]
    r = results(world)
    machine = json.loads((r / "machine.json").read_text())
    assert machine["cpus"] == [2, 3, 4, 5]
    assert machine["one_vcpu"] == {"vcpu": 3, "siblings": [3, 5], "siblings_outside_pod": []}
    m = json.loads((r / "m9.json").read_text())
    assert [x["name"] for x in m["passes"]] == PASSES and m["price_read_at"] == PRICE["read_at"]
    assert [x["marks"] for x in m["passes"]] == [[], [], [], []]
    assert [x.get("siblings_outside_pod") for x in m["passes"]] == [None, None, [], []]
    # 2 s a query: 1,000 queries hold a vCPU for 2,000 s; at 0.04 USD per
    # vCPU-hour, 0.0222 USD. A peak of 3 GiB fits cpu3c's 2 GB on 4 vCPUs.
    d = m["passes"][0]["depths"][0]
    assert d["usd_per_1000_cpu3g"] == pytest.approx(1000 * 2 / 3600 * 0.04)
    assert d["usd_per_1000_cpu3c"] == pytest.approx(1000 * 2 / 3600 * 0.03)
    assert "usd_per_1000_cpu3g" not in m["passes"][2]["depths"][0]
    steps = [ln.split("\t")[0] for ln in (r / "steps.tsv").read_text().splitlines()]
    assert steps == ["make build", "machine", "inputs"] + [f"pass {x}" for x in PASSES] + ["report", "done"]
    assert all((r / f"{x}.json").exists() and (r / f"{x}.tsv").exists() for x in PASSES)


# Without a vCPU whose SMT sibling is the pod's, the passes on one run on the
# lowest; they are marked when its sibling is outside the pod, and not when
# it has none.
@pytest.mark.parametrize("siblings,outside,marks", [
    ({"2": "2,10", "3": "3,11", "4": "4,12", "5": "5,13"}, [10], ["sibling outside the pod"]),
    ({"2": "2", "3": "3", "4": "4", "5": "5"}, [], [])])
def test_the_passes_on_one_without_a_pair_of_siblings(world, siblings, outside, marks):
    p = job(world, {"siblings": siblings})
    assert p.returncode == 0, p.stdout + p.stderr
    assert "on one vCPU on 2" in p.stdout
    assert [x[x.index("-cpus-given") + 1] for x in calls(world) if x[0] == "rerank"][2:] == ["2", "2"]
    one = json.loads((results(world) / "machine.json").read_text())["one_vcpu"]
    assert one == {"vcpu": 2, "siblings": [int(c) for c in siblings["2"].split(",")], "siblings_outside_pod": outside}
    m = json.loads((results(world) / "m9.json").read_text())
    assert [(x["marks"], x.get("siblings_outside_pod")) for x in m["passes"]] == [
        ([], None), ([], None), (marks, outside), (marks, outside)]


# A pass is marked when its vCPUs' steal exceeds 1% of their time, or the
# cgroup's nr_throttled or the swap in use rises across it.
@pytest.mark.parametrize("cfg,marks", [({"steal": 0.01}, []), ({"steal": 0.0101}, ["steal"]),
                                       ({"throttled": 1}, ["throttling"]), ({"swap": [8, 8]}, []),
                                       ({"swap": [0, 8]}, ["swap"])])
def test_marks(world, cfg, marks):
    p = job(world, cfg)
    assert p.returncode == 0, p.stdout + p.stderr
    m = json.loads((results(world) / "m9.json").read_text())
    assert [x["marks"] for x in m["passes"]] == [marks] * 4


def test_a_failed_check_ends_the_job_with_3(world):
    p = job(world, {"rerank": 3})
    assert p.returncode == 3, p.stdout + p.stderr
    assert len([x for x in calls(world) if x[0] == "rerank"]) == 1
    assert json.loads((results(world) / "minilm-all.json").read_text())["check"]["passes"] is False
    assert not (results(world) / "m9.json").exists()


def test_a_failed_command_exits_1_never_its_status(world):
    p = job(world, {"rerank": 2})
    assert p.returncode == 1 and "cmd/rerank of minilm-all exited with 2" in p.stdout


def test_a_hybrid_that_differs_exits_1(world):
    (world / "repo/results/rerank/hybrid.sha256").write_text("0" * 64 + "  nq.hybrid.run\n")
    p = job(world)
    assert p.returncode == 1 and not [x for x in calls(world) if x[0] == "rerank"]


def test_refuses_to_run_over_results(world):
    results(world).mkdir(parents=True)
    (results(world) / "steps.tsv").write_text("")
    p = job(world)
    assert p.returncode == 1 and "M9 has run here" in p.stdout and not (world / "calls").exists()
