"""Tests of scripts/s4-e2e.sh with fake commands: a selection that exits 3
with its "need" lines until the timings it names exist, and a timer that
writes them."""

import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "s4-e2e.sh")


def fake(path, body):
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    path.chmod(0o755)
    return str(path)


def setup(tmp_path, need="w1 w2", timer_body=None, still=False):
    times = tmp_path / "times"
    times.mkdir()
    # Exits 3 with one need line per missing timing; with still, always 3.
    sel = fake(tmp_path / "selection", f"""
echo "$*" >>{tmp_path}/calls
missing=0
for c in {need}; do
  if [ ! -f {times}/$c.text.jsonl ] || [ "{int(still)}" = 1 ]; then echo "need $c"; missing=1; fi
done
[ $missing = 0 ] && {{ echo selected; exit 0; }}
exit 3
""")
    timer = fake(tmp_path / "timer", timer_body or f'echo "$1" >>{tmp_path}/timed\ntouch {times}/$1.text.jsonl\n')
    return sel, timer


def run(*args):
    return subprocess.run([SCRIPT, *args], capture_output=True, text=True)


def test_times_each_need_then_selects(tmp_path):
    sel, timer = setup(tmp_path)
    r = run(timer, sel, "-tier", "e2e")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "timed").read_text().split() == ["w1", "w2"]
    assert (tmp_path / "calls").read_text().splitlines() == ["-tier e2e", "-tier e2e"]
    assert r.stdout.rstrip().endswith("selected")


def test_selected_at_once(tmp_path):
    sel, timer = setup(tmp_path, need="")
    r = run(timer, sel)
    assert r.returncode == 0 and not (tmp_path / "timed").exists()


def test_still_needs_after_timing(tmp_path):
    sel, timer = setup(tmp_path, still=True)
    r = run(timer, sel)
    assert r.returncode == 1 and "still needs" in r.stderr
    assert len((tmp_path / "calls").read_text().splitlines()) == 2


def test_other_status_stops(tmp_path):
    sel = fake(tmp_path / "selection", "echo 'need w1'\nexit 1\n")
    timer = fake(tmp_path / "timer", f"touch {tmp_path}/timed\n")
    r = run(timer, sel)
    assert r.returncode == 1 and "status 1" in r.stderr and not (tmp_path / "timed").exists()


def test_status_3_without_need(tmp_path):
    sel = fake(tmp_path / "selection", "echo other\nexit 3\n")
    r = run(fake(tmp_path / "timer", "exit 0\n"), sel)
    assert r.returncode == 1 and "no need line" in r.stderr


def test_timer_failure_stops(tmp_path):
    sel, timer = setup(tmp_path, timer_body=f'echo "$1" >>{tmp_path}/timed\nexit 4\n')
    r = run(timer, sel)
    assert r.returncode == 1 and "failed" in r.stderr
    assert (tmp_path / "timed").read_text().split() == ["w1"]
    assert len((tmp_path / "calls").read_text().splitlines()) == 1


def test_usage(tmp_path):
    assert run("only-one").returncode == 2
