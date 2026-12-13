"""Tests of scripts/s4-e2e.sh with fake commands: a selection that exits 3
with its "need CONFIG KIND" lines until the timings it names exist, and a
timer that writes them."""

import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "s4-e2e.sh")


def fake(path, body):
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    path.chmod(0o755)
    return str(path)


def selection(tmp_path, needs):
    """A selection that needs, one stage after another, the timings of each
    group of needs ("config kind" pairs), as the dense finalists' vector
    timings come before the winners' text timings."""
    times = tmp_path / "times"
    times.mkdir(exist_ok=True)
    stages = []
    for group in needs:
        checks = " ".join(f"{c}:{k}" for c, k in group)
        stages.append(f"""
missing=0
for ck in {checks}; do
  c=${{ck%%:*}}; k=${{ck##*:}}
  f={times}/$c.jsonl; [ $k = text ] && f={times}/$c.text.jsonl
  [ -f $f ] || {{ echo "need $c $k"; missing=1; }}
done
[ $missing = 1 ] && exit 3
""")
    return fake(tmp_path / "selection", f'echo "$*" >>{tmp_path}/calls\n' + "".join(stages) + "echo selected\n")


def timer(tmp_path, body=None):
    times = tmp_path / "times"
    return fake(tmp_path / "timer", body or f"""
echo "$1 $2" >>{tmp_path}/timed
f={times}/$1.jsonl; [ "$2" = text ] && f={times}/$1.text.jsonl
touch $f
""")


def run(*args):
    return subprocess.run([SCRIPT, *args], capture_output=True, text=True)


def lines(path):
    return path.read_text().splitlines() if path.exists() else []


def test_two_stages(tmp_path):
    sel = selection(tmp_path, [[("f1", "vector"), ("f2", "vector")], [("w1", "text"), ("w2", "text")]])
    r = run(timer(tmp_path), sel, "-tier", "e2e")
    assert r.returncode == 0, r.stderr
    assert lines(tmp_path / "timed") == ["f1 vector", "f2 vector", "w1 text", "w2 text"]
    assert lines(tmp_path / "calls") == ["-tier e2e"] * 3
    assert r.stdout.rstrip().endswith("selected")


def test_selected_at_once(tmp_path):
    r = run(timer(tmp_path), selection(tmp_path, []))
    assert r.returncode == 0 and lines(tmp_path / "timed") == []


def test_still_needs_on_the_third_run(tmp_path):
    sel = selection(tmp_path, [[("a", "vector")], [("b", "text")], [("c", "text")]])
    r = run(timer(tmp_path), sel)
    assert r.returncode == 1 and "after 3 runs" in r.stderr
    assert len(lines(tmp_path / "calls")) == 3 and lines(tmp_path / "timed") == ["a vector", "b text"]


def test_timer_that_writes_nothing(tmp_path):
    sel = selection(tmp_path, [[("a", "text")]])
    r = run(timer(tmp_path, "exit 0\n"), sel)
    assert r.returncode == 1 and len(lines(tmp_path / "calls")) == 3


def test_other_status_stops(tmp_path):
    sel = fake(tmp_path / "selection", "echo 'need w1 text'\nexit 1\n")
    r = run(timer(tmp_path), sel)
    assert r.returncode == 1 and "status 1" in r.stderr and lines(tmp_path / "timed") == []


def test_status_3_without_need(tmp_path):
    r = run(timer(tmp_path), fake(tmp_path / "selection", "echo other\nexit 3\n"))
    assert r.returncode == 1 and "no need line" in r.stderr


def test_bad_need_line(tmp_path):
    for line in ["need w1", "need w1 audio", "need w1 text extra"]:
        r = run(timer(tmp_path), fake(tmp_path / "selection", f"echo '{line}'\nexit 3\n"))
        assert r.returncode == 1 and "cannot read" in r.stderr, line
    assert lines(tmp_path / "timed") == []


def test_timer_failure_stops(tmp_path):
    sel = selection(tmp_path, [[("w1", "text"), ("w2", "text")]])
    r = run(timer(tmp_path, f'echo "$1 $2" >>{tmp_path}/timed\nexit 4\n'), sel)
    assert r.returncode == 1 and "failed" in r.stderr
    assert lines(tmp_path / "timed") == ["w1 text"] and len(lines(tmp_path / "calls")) == 1


def test_usage():
    assert run("only-one").returncode == 2
