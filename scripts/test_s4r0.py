"""Tests of scripts/s4-r0.sh, round R0's job, with PLAN_ONLY=1: the price
file and the plan it writes, which must hold R0's values and pass cmd/drive's
checks of a plan."""

import json
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
IMAGE = "runpod/base:3.1.0-ubuntu2404@sha256:" + "0" * 64
PRICE = {"read_at": "2026-12-15T00:56:13Z", "types": {
    "cpu3g": {"usd_per_vcpu_hour": 0.04, "memory_gb_per_vcpu": 4},
    "cpu3c": {"usd_per_vcpu_hour": 0.03, "memory_gb_per_vcpu": 2},
    "cpu3m": {"usd_per_vcpu_hour": 0.05, "memory_gb_per_vcpu": 8}}}


def job(tmp_path, price=PRICE, image=IMAGE):
    """Runs the job as scripts/s4-pod.sh would, with PLAN_ONLY=1 and the
    rehearsal's settings unset."""
    e = {k: v for k, v in os.environ.items() if k not in ("SERVER_CPUS", "LOAD_CPUS", "HEADROOM_RATES")}
    e.update(S4_RESULTS=str(tmp_path / "results"), WORK=str(tmp_path / "work"), PLAN_ONLY="1", IMAGE=image,
             PRICE=json.dumps(price))
    return subprocess.run(["scripts/s4-r0.sh"], capture_output=True, text=True, env=e, cwd=REPO)


def test_the_plan_is_r0s(tmp_path):
    p = job(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    results = tmp_path / "results"
    assert json.loads((results / "price.json").read_text()) == PRICE
    plan = json.loads((results / "drive/r0.plan.json").read_text())
    assert plan["out"] == str(results / "drive/r0") and plan["image"] == IMAGE
    assert (plan["server_cpus"], plan["load_cpus"], plan["ceiling"]) == (8, 8, 0)
    assert (plan["headroom"]["load_cpus"], plan["headroom"]["rates"]) == ([8, 4], [])
    [c] = plan["configs"]
    [t] = plan["timings"]
    assert plan["r0"] == {"config": c["name"]}
    assert t["serve"][t["serve"].index("-times") + 1] == c["times"] and c["times"].startswith(plan["out"] + "/")
    assert t["serve"][:5] == c["serve"][:5] and "bm25" in t["serve"] and "bm25" in c["load"]
    assert not (tmp_path / "work").exists()


def test_a_price_without_a_type_writes_nothing(tmp_path):
    p = job(tmp_path, {"read_at": PRICE["read_at"], "types": {"cpu3g": PRICE["types"]["cpu3g"]}})
    assert p.returncode == 1 and "PRICE needs" in p.stderr
    assert not (tmp_path / "results/price.json").exists() and not (tmp_path / "results/drive/r0.plan.json").exists()


def test_an_image_without_a_digest_writes_nothing(tmp_path):
    p = job(tmp_path, image=IMAGE.split("@")[0])
    assert p.returncode == 1 and "IMAGE must be" in p.stdout
    assert not (tmp_path / "results/price.json").exists() and not (tmp_path / "results/drive/r0.plan.json").exists()


@pytest.mark.skipif(shutil.which("go") is None, reason="needs Go")
def test_drive_accepts_the_plan(tmp_path):
    assert job(tmp_path).returncode == 0
    path = tmp_path / "results/drive/r0.plan.json"
    plan = json.loads(path.read_text())
    # An out directory whose parent is missing stops drive right after it
    # has read and checked the plan, before it measures anything.
    plan["out"] = str(tmp_path / "absent/r0")
    path.write_text(json.dumps(plan))
    drive = tmp_path / "drive"
    subprocess.run(["go", "build", "-o", str(drive), "./cmd/drive"], cwd=REPO, check=True)
    p = subprocess.run([str(drive), "-plan", str(path)], capture_output=True, text=True)
    assert (p.returncode, p.stderr) == (1, f"drive: mkdir {plan['out']}: no such file or directory\n")
