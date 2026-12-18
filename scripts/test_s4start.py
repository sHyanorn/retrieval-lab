"""Tests of the serving rounds' pod scripts: scripts/s4-start.sh and
scripts/s4-pod.sh in their dry run (the deletion printed, the job a shell
command, the tools not installed), and scripts/s4-expired.py.

The start command fetches the repository at HEAD, so the tests that run it
are skipped while the scripts differ from HEAD."""

import datetime as dt
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DELETE = "dry run: curl -fsS -X DELETE -H 'Authorization: Bearer $RUNPOD_API_KEY' https://api.runpod.io/v2/pods/test"

spec = importlib.util.spec_from_file_location("s4expired", os.path.join(HERE, "s4-expired.py"))
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)


def committed():
    paths = ["scripts/s4-start.sh", "scripts/s4-pod.sh", "scripts/export6.py", "scripts/carry6.py"]
    return subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", *paths]).returncode == 0


needs_head = pytest.mark.skipif(not committed(), reason="the pod scripts differ from HEAD")


def start(tmp_path, wait=120, after=None, **env):
    """Runs the start command as a pod would, and returns its exit status,
    its log and the volume."""
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    with open(os.path.join(HERE, "s4-start.sh")) as f:
        cmd = f.read()
    vol = tmp_path / "vol"
    e = dict(os.environ, DRY_RUN="1", COMMIT=head, REPO_URL=REPO, WORK=str(tmp_path / "work"), VOL=str(vol),
             RUNPOD_POD_ID="test", ROUND="R1", SKIP_SETUP="1", COPY_MIN="0.05", GRACE_MIN="0.05")
    e.update(env)
    e = {k: v for k, v in e.items() if v is not None}
    out = tmp_path / "log"
    with open(out, "w") as f:
        p = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, env=e, start_new_session=True)
        try:
            if after:
                after(p, out)
            if wait:
                p.wait(timeout=wait)
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)  # the time-limit timer
            except ProcessLookupError:
                pass
    return p.returncode, out.read_text(), vol


JOB = ('mkdir -p "$S4_RESULTS/r1/a" && echo "{}" > "$S4_RESULTS/r1/a/summary.json" && printf "q\\t1\\n" > "$S4_RESULTS/r1/a/times.tsv"'
       ' && printf "raw\\n" > "$S4_RESULTS/r1/a/records.tsv" && echo "deadline $S4_DEADLINE round $S4_ROUND"')


@needs_head
def test_job_results_are_copied_out_before_the_deletion(tmp_path):
    t = time.time()
    rc, log, vol = start(tmp_path, HARD_LIMIT_MIN="1.5", JOB=JOB)
    assert rc == 0, log
    assert time.time() - t < 60
    assert log.rstrip().endswith(DELETE)
    assert log.index("=== s4 copy done ===") < log.index("exit: deleting the pod")
    assert "round R1" in log and "job exit 0" in log
    keep = (vol / "s4/R1/keep.sha256").read_text().splitlines()
    assert [line.split("  ", 1)[1] for line in keep] == ["results/r1/a/summary.json", "results/r1/a/times.tsv"]
    manifest = (vol / "s4/R1/export/manifest.tsv").read_text()
    assert "s4-R1.tar.gz.001" in manifest and "=== s4 manifest ===" in log
    v = subprocess.run([sys.executable, os.path.join(HERE, "export6.py"), "verify", "--dir", str(vol / "s4/R1/export"), "--name", "s4-R1",
                        "--list", str(vol / "s4/R1/keep.sha256")], capture_output=True, text=True, cwd=str(vol / "s4/R1"))
    assert v.returncode == 0, v.stdout + v.stderr
    pods = list((vol / "s4/pods").iterdir())
    assert len(pods) == 1
    rec = json.loads(pods[0].read_text())
    assert rec["pod"] == "test" and rec["round"] == "R1" and rec["hard_limit_min"] == 1.5
    assert (vol / "s4/R1/log").is_dir() and any((vol / "s4/R1/log").iterdir())


@needs_head
def test_a_failed_job_is_copied_out_and_deleted(tmp_path):
    rc, log, vol = start(tmp_path, HARD_LIMIT_MIN="1.5", JOB=JOB + " && exit 3")
    assert rc == 3, log
    assert "job exit 3" in log and "=== s4 copy done ===" in log
    assert log.rstrip().endswith(DELETE)
    assert (vol / "s4/R1/export/manifest.tsv").exists()


@needs_head
def test_the_job_is_stopped_at_its_deadline(tmp_path):
    # A limit of 30 s, 6 s each for the copy and the grace: the deadline
    # falls 18 s after the start.
    t = time.time()
    rc, log, vol = start(tmp_path, HARD_LIMIT_MIN="0.5", COPY_MIN="0.1", GRACE_MIN="0.1", JOB=JOB + " && sleep 600")
    assert rc == 124, log
    assert time.time() - t < 30
    assert "the job reached its deadline" in log and "=== s4 copy done ===" in log
    assert log.rstrip().endswith(DELETE)
    assert "results/r1/a/summary.json" in (vol / "s4/R1/keep.sha256").read_text()


@needs_head
def test_the_hard_limit_deletes_a_pod_whose_job_ignores_its_deadline(tmp_path):
    # The job ignores SIGTERM, so timeout's SIGKILL comes a minute after the
    # deadline; the pod's own limit of 20 s comes first.
    def watch(p, out):
        end = time.time() + 40
        while time.time() < end and "time limit: deleting the pod" not in out.read_text():
            time.sleep(0.5)
    t = time.time()
    # The shell still waits for the job when the limit deletes the pod, which
    # on a pod ends everything; here the test stops them.
    rc, log, vol = start(tmp_path, wait=None, after=watch, HARD_LIMIT_MIN="0.34", COPY_MIN="0", GRACE_MIN="0",
                         JOB="trap '' TERM; sleep 600")
    assert "time limit: deleting the pod" in log
    assert 18 < time.time() - t < 40
    assert DELETE in log


@needs_head
def test_a_signal_stops_the_job_and_deletes_the_pod(tmp_path):
    def term(p, out):
        end = time.time() + 30
        while time.time() < end and "job: " not in out.read_text():
            time.sleep(0.2)
        time.sleep(1)
        os.kill(p.pid, signal.SIGTERM)
    rc, log, vol = start(tmp_path, after=term, HARD_LIMIT_MIN="2", JOB=JOB + " && sleep 600")
    assert rc == 143, log
    assert "signal: stopping" in log and DELETE in log
    # The copy-out runs before the deletion.
    assert log.index("=== s4 copy done ===") < log.index("exit: deleting the pod")
    assert "results/r1/a/summary.json" in (vol / "s4/R1/keep.sha256").read_text()


@needs_head
def test_the_deadline_in_the_name_ends_the_limit(tmp_path):
    # A deadline 100 s ahead, cut to its minute (40 to 100 s ahead), ends a
    # limit of 10 minutes: with 6 s each for the copy and the grace, the job
    # is stopped at it.
    end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=100)
    t = time.time()
    rc, log, vol = start(tmp_path, wait=150, HARD_LIMIT_MIN="10", COPY_MIN="0.1", GRACE_MIN="0.1",
                         DEADLINE=f"{end:%Y%m%dT%H%MZ}", JOB=JOB + " && sleep 600")
    assert rc == 124, log
    assert time.time() - t < 110
    assert f"deleting itself by {end:%Y-%m-%dT%H:%M}:00Z" in log


def test_without_a_limit_or_a_round_the_pod_deletes_itself_at_once(tmp_path):
    with open(os.path.join(HERE, "s4-start.sh")) as f:
        cmd = f.read()
    base = {k: v for k, v in os.environ.items() if k not in ("HARD_LIMIT_MIN", "ROUND")}
    base.update(DRY_RUN="1", COMMIT="x", WORK=str(tmp_path), VOL=str(tmp_path / "vol"), RUNPOD_POD_ID="test")
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=base, timeout=30)
    assert p.returncode == 1 and "HARD_LIMIT_MIN is not set" in p.stdout and p.stdout.rstrip().endswith(DELETE)
    out = tmp_path / "log"
    with open(out, "w") as f:
        # The time-limit timer holds the log open: wait for the shell alone.
        p = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, env=dict(base, HARD_LIMIT_MIN="5", ROUND="R9"),
                             start_new_session=True)
        try:
            p.wait(timeout=30)
        finally:
            os.killpg(p.pid, signal.SIGKILL)
    stdout = out.read_text()
    assert p.returncode == 1 and "ROUND must be" in stdout and stdout.rstrip().endswith(DELETE)


@pytest.mark.parametrize("env, message", [({"HARD_LIMIT_MIN": "90m"}, "HARD_LIMIT_MIN must be a number"),
                                          ({"HARD_LIMIT_MIN": "5", "DEADLINE": "2026-12-21"}, "DEADLINE must be"),
                                          ({"HARD_LIMIT_MIN": "5", "DEADLINE": "20200101T0000Z"}, "DEADLINE has passed")])
def test_a_bad_limit_deletes_the_pod_at_once(tmp_path, env, message):
    with open(os.path.join(HERE, "s4-start.sh")) as f:
        cmd = f.read()
    e = dict(os.environ, DRY_RUN="1", COMMIT="x", WORK=str(tmp_path), VOL=str(tmp_path / "vol"), RUNPOD_POD_ID="test", ROUND="R1", **env)
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=e, timeout=30)
    assert p.returncode == 1 and message in p.stdout and p.stdout.rstrip().endswith(DELETE)


def utc(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)


def test_name():
    assert X.name("R1", 1560, utc("2026-12-20T10:00:00")) == "rl-s4-R1-until-20261221T1200Z"
    assert X.name("R2a", 90, utc("2026-12-20T10:00:30")) == "rl-s4-R2a-until-20261220T1131Z"
    assert X.name("M9", 420, utc("2026-12-20T10:00:00")) == "rl-s4-M9-until-20261220T1700Z"
    with pytest.raises(SystemExit):
        X.name("R9", 10, utc("2026-12-20T10:00:00"))


def test_expired():
    listing = {"pods": [
        {"id": "a", "name": "rl-s4-R1-until-20261221T1200Z"},
        {"id": "b", "name": "rl-s4-R0-until-20261221T1150Z"},
        {"id": "c", "name": "rl-s4-R2b-oops"},
        {"id": "d", "name": "someone-else"},
        {"id": "e", "name": None},
    ]}
    now = utc("2026-12-21T12:10:00")
    assert X.expired(listing, now, 15) == [("b", "rl-s4-R0-until-20261221T1150Z", "20 min past its deadline"),
                                           ("c", "rl-s4-R2b-oops", "no deadline in the name")]
    assert [r[0] for r in X.expired(listing["pods"], utc("2026-12-21T12:15:00"), 15)] == ["a", "b", "c"]
    assert [r[0] for r in X.expired({"data": []}, now, 15)] == []
    with pytest.raises(SystemExit):
        X.expired({"other": 1}, now, 15)


def test_expired_command(tmp_path):
    f = tmp_path / "pods.json"
    f.write_text(json.dumps([{"id": "b", "name": "rl-s4-R0-until-20261221T1150Z"}]))
    script = os.path.join(HERE, "s4-expired.py")
    p = subprocess.run([sys.executable, script, "expired", str(f), "--now", "2026-12-21T12:10:00Z"], capture_output=True, text=True)
    assert p.returncode == 3 and p.stdout == "b\trl-s4-R0-until-20261221T1150Z\t20 min past its deadline\n"
    p = subprocess.run([sys.executable, script, "expired", str(f), "--now", "2026-12-21T12:00:00Z"], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout == ""
