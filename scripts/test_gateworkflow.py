"""action.yml as the workflows of docs/GATE.md and docs/OWN-DATA.md call it: a candidate that passes, one that fails and
one of which the queries cannot tell, the line that lets the last through, no qrels, and a binary that is not the release's.

GitHub runs a composite action's steps with bash -eo pipefail and skips those after a failed one; run_action does the
same, puts the inputs and the outputs of steps into the expressions, gives the files that upload-artifact would keep,
and refuses a key that it does not know. GATE_RELEASES points to a directory with this checkout's gate. CI also runs the
action itself, on three systems.
"""

import hashlib
import json
import os
import platform
import re
import subprocess

import pytest
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def file_of(name, pattern):
    with open(os.path.join(REPO, "docs", name), encoding="utf-8") as f:
        return re.search(pattern, f.read())[1]


def call_in(name):
    """What the workflow of the document hands to the action."""
    steps = yaml.safe_load(file_of(name, r"(?ms)^```yaml\n(.*?)^```$"))
    steps = steps["jobs"]["gate"]["steps"] if isinstance(steps, dict) else steps
    [step] = [s for s in steps if s.get("uses", "").startswith("sHyanorn/retrieval-lab@")]
    return step["with"]


with open(os.path.join(REPO, "action.yml"), encoding="utf-8") as action:
    ACTION = yaml.safe_load(action)
VERSION = re.search(r"version=(\S+)", ACTION["runs"]["steps"][0]["run"])[1]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """The files of a release, of this checkout's gate."""
    files = tmp_path_factory.mktemp("releases") / VERSION
    files.mkdir()
    name = "gate-linux-arm64" if platform.machine() == "aarch64" else "gate-linux-amd64"
    subprocess.run(["go", "build", "-o", str(files / name), "./cmd/gate"], cwd=REPO, check=True)
    (files / "SHA256SUMS").write_text(f"{hashlib.sha256((files / name).read_bytes()).hexdigest()}  {name}\n{'0' * 64}  another\n")
    return files


def run_action(tmp_path, release, given, **env):
    """Run the action in tmp_path/repo. Return its exit status, its log, the summary of the run and the files that it keeps."""
    assert set(given) <= set(ACTION["inputs"])
    inputs = {name: given.get(name, about.get("default", "")) for name, about in ACTION["inputs"].items()}
    repo, files = tmp_path / "repo", {n: tmp_path / n for n in ("GITHUB_PATH", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY")}
    for f in files.values():
        f.write_text("")
    machine = {"RUNNER_OS": "Linux", "RUNNER_ARCH": "ARM64" if platform.machine() == "aarch64" else "X64", "RUNNER_TEMP": str(tmp_path / "temp"), "GATE_RELEASES": release.parent.as_uri()}
    outputs, log, kept, status = {}, "", None, 0

    def filled(text):
        return re.sub(r"\$\{\{ (inputs|steps\.gate\.outputs)\.(\w+) \}\}", lambda m: (inputs if m[1] == "inputs" else outputs)[m[2]], str(text))

    for s in ACTION["runs"]["steps"]:
        assert set(s) <= {"name", "id", "shell", "env", "run", "uses", "with"}, s
        if "uses" in s:
            assert re.fullmatch(r"actions/upload-artifact@[0-9a-f]{40}", s["uses"])
            kept = filled(s["with"]["name"]), {p: (repo / p).read_text(encoding="utf-8") for p in filled(s["with"]["path"]).split() if (repo / p).is_file()}
            continue
        path = os.pathsep.join([*files["GITHUB_PATH"].read_text().split(), os.environ["PATH"]])
        (tmp_path / "step.sh").write_text(filled(s["run"]), encoding="utf-8")
        step = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", str(tmp_path / "step.sh")], cwd=repo, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, **machine, **{n: str(f) for n, f in files.items()}, **env, **{n: filled(v) for n, v in s.get("env", {}).items()}, "PATH": path})
        log, status = log + step.stdout, step.returncode
        if status:
            break
        outputs.update(line.split("=", 1) for line in files["GITHUB_OUTPUT"].read_text().split())
    return status, log, files["GITHUB_STEP_SUMMARY"].read_text(encoding="utf-8"), kept


def annotations(log, kind):
    return [line.removeprefix(f"::{kind}::") for line in log.splitlines() if line.startswith(f"::{kind}::")]


@pytest.mark.parametrize("lost, empty, lacks, judged, status, verdict, let_through", [
    (0, 0, 0, True, 0, "gate: pass: ", None),
    (20, 0, 0, True, 2, "gate: fail: searches that got much worse: 20, ", False),
    (1, 0, 0, True, 3, "gate: cannot tell: the average ", True),
    (3, 0, 0, True, 3, "gate: cannot tell: the average ", False),
    (20, 0, 0, False, 3, "gate: cannot tell: the loss may come from documents that nobody has judged; the candidate's top 10 lacks 0 of the 20 relevant ones in the baseline's; to_judge in the report lists 40: ", False),
    (0, 1, 0, True, 3, "gate: cannot tell: the average ", True),
    (0, 0, 1, True, 0, "gate: pass: ", None),
], ids=["passes", "fails", "cannot tell", "would probably not pass", "unjudged", "found nothing", "did not run one"])
def test_verdicts(tmp_path, release, lost, empty, lacks, judged, status, verdict, let_through):
    """The relevant document of the first lost queries of 20 falls from rank 1 to rank 3, below two others that the serving run lacks, judged or not, and the last empty ones find nothing. Of 40 more queries, none of which changes, the candidate does not run one that the serving search finds nothing relevant for."""
    given = call_in("GATE.md")
    repo = tmp_path / "repo"
    (repo / "search").mkdir(parents=True)
    n = 60 if lacks else 20

    def run(lost, empty=0, lacks=0):
        ranked = {q: "new worse good" if q <= lost else "none" if n - empty < q else "bad" if q == 60 else "good bad" for q in range(1, n + 1 - lacks)}
        return "".join(f"q{q} Q0 {d} {i} {9 - i} t\n" for q, docs in ranked.items() for i, d in enumerate(docs.split()))

    others = "q{0} 0 bad 0\n" + ("q{0} 0 new 0\nq{0} 0 worse 0\n" if judged else "")
    contents = {"qrels": "".join(f"q{q} 0 good 1\n" + others.format(q) for q in range(1, n + 1)), "queries": json.dumps({f"q{q}": f"what is {q}" for q in range(1, n + 1)}),
                "baseline": run(0), "candidate": run(lost, empty, lacks)}
    assert set(given) == set(contents)
    for name, text in contents.items():
        (repo / given[name]).write_text(text)
    got, log, summary, (name, kept) = run_action(tmp_path, release, given)
    assert got == status and name == "gate-report" and "    " + verdict in summary, log
    # A red job has every reason for a failure as an annotation, or else the summary's last line, and a green one none.
    lines = summary.replace("    gate: ", "gate: ").splitlines()
    reasons = [x for x in lines if x.startswith("gate: fail: ")] or lines[-1:]
    if status == 2:
        reasons[0] += '; the queries that lost the most: q1 "what is 1", q10 "what is 10", q11 "what is 11"'
    reasons[-1] = reasons[-1].replace("judge.html holds", "judge.html, in the file gate-report that this run keeps, holds")
    assert annotations(log, "error") == ([] if status == 0 else reasons) and (len(reasons) > 1) == (status == 2)
    # A green one names the queries that the candidate did not run.
    assert annotations(log, "warning") == (['gate: 1 queries missing from the candidate run, scored 0: q60 "what is 60"'] if lacks else [])
    assert set(kept) == {"report.json", "judge.html", given["candidate"]}
    report = json.loads(kept["report.json"])
    assert len(report["to_judge"]) == (0 if judged else 40) and ('"id":"new"' in kept["judge.html"]) == (not judged)
    if status:  # the step of docs/GATE.md that lets a release through
        condition = file_of("GATE.md", r"jq -e '([^']+)' report\.json")
        assert (subprocess.run(["jq", "-e", condition], input=kept["report.json"], check=False, capture_output=True, text=True).returncode == 0) == let_through


def test_a_question_is_no_command(tmp_path, release):
    """GitHub takes ##[...] anywhere in a line, and :: after spaces, for a command, unless the log has stopped them."""
    repo = tmp_path / "repo"
    repo.mkdir()
    text = "::add-mask::x ##[add-mask]y"
    for name, c in {"qrels": {"q1": {"a": 1, "b": 0}}, "queries": {"q1": text}, "baseline": {"q1": {"a": 1}}, "candidate": {"q1": {"b": 1, "a": 0.5}}}.items():
        (repo / name).write_text(json.dumps(c))
    _, log, summary, _ = run_action(tmp_path, release, {n: n for n in ("qrels", "queries", "baseline", "candidate")})
    before, token, inside, after = re.fullmatch(r"(?s)(.*?)::stop-commands::(\d+)\n(.*)::\2::\n(.*)", log).groups()
    assert text in inside and text in summary and after == "" and token not in inside
    assert all(line.startswith(("::error::", "gate-linux")) for line in before.splitlines())


def test_without_qrels(tmp_path, release):
    """The first look: a red job whose page has the documents. The error names it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for name, c in {"queries": {"q1": "what"}, "baseline": {"q1": [{"id": "a", "text": "A"}]}, "candidate": {"q1": [{"id": "b", "text": "B"}]}}.items():
        (repo / name).write_text(json.dumps(c))
    status, log, _, (_, kept) = run_action(tmp_path, release, {"name": "first look"} | {n: n for n in ("queries", "baseline", "candidate")})
    assert status == 3 and annotations(log, "error") == ["gate: cannot tell: nobody has judged a document yet; judge.html, in the file first look that this run keeps, holds 2 documents of 1 queries to judge, in a browser"]
    assert '"text":"A"' in kept["judge.html"]


@pytest.mark.parametrize("env, says", [
    ({"RUNNER_ARCH": "RISCV"}, "::error::" + VERSION + " has no binary for Linux on RISCV"),
    ({}, "FAILED"),
], ids=["no binary", "another file"])
def test_binary_that_is_not_the_release_s(tmp_path, release, env, says):
    (tmp_path / "repo").mkdir()
    other = tmp_path / "other" / VERSION
    other.mkdir(parents=True)
    for f in release.iterdir():
        (other / f.name).write_bytes(f.read_bytes() + (b"" if f.name == "SHA256SUMS" else b"x"))
    status, log, summary, kept = run_action(tmp_path, other, {}, **env)
    assert status == 1 and says in log and summary == "" and kept is None


@pytest.mark.parametrize("loss, status", [("1", 0), ("0", 3)])
def test_hints(tmp_path, release, loss, status):
    """Each hint of the summary is a warning on the pull request, also where the job is green, and the summary's one reason no hint."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "qrels").write_text("".join(f"q{q} 0 good 5\nq{q} 0 bad 1\n" for q in range(1, 21)))
    for name, first in (("baseline", 0), ("candidate", 2)):
        (repo / name).write_text("".join(f"q{q} Q0 {'bad' if q <= first else 'good'} 1 9 t\nq{q} Q0 {'good' if q <= first else 'bad'} 2 8 t\n" for q in range(1, 21)))
    got, log, _, _ = run_action(tmp_path, release, {"flags": f"-max-loss {loss}"} | {n: n for n in ("qrels", "baseline", "candidate")})
    hints = ["gate hint: qrels has no grade of 0 or below, "] + ["gate hint: -max-loss 1 accepts a loss of 1.0000 "] * (loss == "1")
    lines = annotations(log, "warning")
    assert got == status and len(lines) == len(hints) and all(x.startswith(h) for x, h in zip(lines, hints)), log
    assert "gate hint: " not in "".join(annotations(log, "error"))


@pytest.mark.parametrize("lost, unserved, status, verdict", [(0, 0, 0, "gate: pass: "), (30, 0, 2, "gate: fail: "), (0, 1, 0, "gate: pass: ")], ids=["passes", "fails", "production found nothing for one"])
def test_a_list_of_questions(tmp_path, release, lost, unserved, status, verdict):
    """The call of docs/OWN-DATA.md, on 100 questions of which the candidate loses the first lost and production has none for the first unserved."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def found(lost):
        return {f"q{q}": [{"id": f"{q}-{i}", "text": "within 30 days" if i == 3 and q > lost else "wool"} for i in range(5)] for q in range(1, 101)}

    (repo / "judge.py").write_text(file_of("OWN-DATA.md", r"(?ms)^```python\n(import json\nimport re\n.*?)^```$"), encoding="utf-8")
    for name, c in {"questions": {f"q{q}": {"question": "?", "quotes": ["within 30 days"]} for q in range(1, 101)}, "serving": found(0) | {f"q{q}": [] for q in range(1, unserved + 1)}, "candidate": found(lost)}.items():
        (repo / f"{name}.json").write_text(json.dumps(c))
    got, log, summary, (_, kept) = run_action(tmp_path, release, call_in("OWN-DATA.md"))
    assert got == status and "    " + verdict in summary and "Recall@5" in summary
    errors = annotations(log, "error")
    assert bool(errors) == (status != 0) and all(x.startswith(verdict) for x in errors)
    assert annotations(log, "warning") == (['gate: 1 queries without a result in the baseline run, scored 0: q1 "?"'] if unserved else [])
    # The run keeps the file that becomes serving.json with the release.
    assert json.loads(kept["report.json"])["metric"] == "recall@5" and json.loads(kept["candidate.json"]) == found(lost)


@pytest.mark.parametrize("script, flags, reason", [
    ('gate $FILES "$@"; echo done', "", "gate: fail: "),
    ('gate $FILES "$@" | tee log', "", "gate: fail: "),
    ("gate $FILES -out other.json", "-max-loss 1%", None),
    (None, "-version", None),
], ids=["another command last", "a pipe", "without the flags", "-version"])
def test_a_green_end_without_a_pass(tmp_path, release, script, flags, reason):
    """Each ends with 0 on a candidate that fails, or that the script judges by itself, beside the report of an earlier run that passed."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "report.json").write_text('{\n  "verdict": "pass"\n}\n')
    files = {"qrels": {"good": 1, "bad": 0}, "baseline": {"good": 2, "bad": 1}, "candidate": {"good": 2, "bad": 1} if reason is None else {"bad": 1}}
    for name, docs in files.items():
        (repo / name).write_text(json.dumps({f"q{q}": docs for q in range(20)}))
    (repo / "run.sh").write_text("FILES='-qrels qrels -baseline baseline -candidate candidate'\n" + (script or ""))
    status, log, summary, (_, kept) = run_action(tmp_path, release, {"flags": flags} | ({"command": "bash run.sh"} if script else {n: n for n in files}))
    *reasons, last = annotations(log, "error")
    assert status == 1 and last.startswith("gate: what ran ended with 0, but report.json holds no verdict that passes; ") and last in summary, log
    assert bool(reasons) == bool(reason) and all(x.startswith(reason) for x in reasons) and ("report.json" in kept) == bool(reason)
