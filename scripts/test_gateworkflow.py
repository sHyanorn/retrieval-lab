"""The GitHub Actions workflow of docs/GATE.md, In CI, run as it is written there, with a candidate that
passes, one that fails and one of which the queries cannot tell, with the line that lets the last through,
but not a loss that nobody has judged, and with searches that fail before the gate runs.

GitHub runs a step's script with bash -e, skips the steps after a failed one but for those with
if: always(), runs one with if: failure() after a failed one alone, and fails the job when a step fails;
run_job does the same, gives the text of the file that a step uploads as its output, and refuses a key it does not know. A bare clone of this checkout with the version's tag on HEAD stands in for GitHub, so go install
builds this commit's gate under the version that the document names.
"""

import json
import os
import re
import subprocess

import pytest
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE = "github.com/sHyanorn/retrieval-lab"


def workflow():
    with open(os.path.join(REPO, "docs", "GATE.md"), encoding="utf-8") as f:
        return yaml.safe_load(re.search(r"(?ms)^```yaml\n(.*?)^```$", f.read())[1])


def run_job(steps, cwd, env):
    """Run the steps in cwd, and return the exit status and the output of each that ran, by its name or script."""
    done, failed = {}, False
    for s in steps:
        when = s.get("if", "success()")
        assert set(s) <= {"uses", "with", "name", "if", "run"} and when in ("success()", "failure()", "always()"), s
        if re.fullmatch(r"actions/(checkout|setup-go)@v\d+", s.get("uses", "")):  # the checkout is cwd, and Go is installed
            continue
        if when != "always()" and failed != (when == "failure()"):
            continue
        if "uses" in s:
            assert re.fullmatch(r"actions/upload-artifact@v\d+", s["uses"]) and s["with"]["if-no-files-found"] == "ignore", s
            kept = {f.name: f.read_text(encoding="utf-8") for path in s["with"]["path"].split() for f in cwd.glob(path)}
            done[s["name"]] = 0, kept
        else:
            (cwd / "step.sh").write_text(s["run"], encoding="utf-8")
            step = subprocess.run(["bash", "-e", "step.sh"], cwd=cwd, env=env, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            done[s.get("name", s["run"])] = step.returncode, step.stdout
            failed = failed or step.returncode != 0
    return done


def file_of(name, pattern):
    with open(os.path.join(REPO, "docs", name), encoding="utf-8") as f:
        return re.search(pattern, f.read())[1]


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    """The document's steps, the version they install, and an environment in which go install finds it."""
    jobs = workflow()["jobs"]
    assert list(jobs) == ["gate"] and set(jobs["gate"]) == {"runs-on", "steps"}
    steps = jobs["gate"]["steps"]
    tag = re.search(r"cmd/gate@(\S+)", " ".join(s.get("run", "") for s in steps))[1]
    tmp = tmp_path_factory.mktemp("go")
    git("clone", "-q", "--bare", REPO, str(tmp / "origin"))
    git("-C", str(tmp / "origin"), "tag", "-f", tag, git("-C", REPO, "rev-parse", "HEAD"))
    env = {**os.environ, "GOBIN": str(tmp / "bin"), "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}", "GOPRIVATE": MODULE,
           "GOMODCACHE": str(tmp / "mod"), "GOFLAGS": "-modcacherw", "GIT_CONFIG_COUNT": "1",
           "GIT_CONFIG_KEY_0": f"url.{tmp / 'origin'}.insteadOf", "GIT_CONFIG_VALUE_0": f"https://{MODULE}"}
    return steps, tag, env


@pytest.mark.parametrize("lost, empty, judged, let_through, status, verdict", [
    (0, 0, True, False, 0, "gate: pass: "),
    (20, 0, True, False, 2, "gate: fail: searches that got much worse: 20, "),
    (1, 0, True, False, 3, "gate: cannot tell: the average "),
    (1, 0, True, True, 0, "gate: cannot tell: the average "),
    (3, 0, True, True, 1, "gate: cannot tell: the average "),
    (20, 0, True, True, 1, "gate: fail: searches that got much worse: 20, "),
    (20, 0, False, False, 3, "gate: cannot tell: the loss may come from documents that nobody has judged; the candidate's top 10 lacks 0 of the 20 relevant ones in the baseline's; to_judge in the report lists 40: "),
    (20, 0, False, True, 1, "gate: cannot tell: the loss may come from documents that nobody has judged; "),
    (0, 1, True, True, 0, "gate: cannot tell: the average "),
], ids=["passes", "fails", "cannot tell", "let through", "would probably not pass", "fails even so", "unjudged", "unjudged even so", "found nothing"])
def test_workflow(tmp_path, installed, lost, empty, judged, let_through, status, verdict):
    """The relevant document of the first lost queries of 20 falls from rank 1 to rank 3, below two others that the serving run lacks, judged or not, and the last empty ones find nothing.

    With one lost, more queries can settle it. With 3 the mean itself loses more than is accepted, though no rule fails.
    """
    steps, tag, env = installed
    if let_through:
        with open(os.path.join(REPO, "docs", "GATE.md"), encoding="utf-8") as f:
            line = re.search(r"end the gate's line with `(2> summary\.txt [^`]+)`", f.read())[1]
        steps = [{**s, "run": s["run"].replace("2> summary.txt", line)} if s.get("name") == "Gate" else s for s in steps]
    search, summary = tmp_path / "repo" / "search", tmp_path / "step-summary.md"
    search.mkdir(parents=True)

    def run(lost, empty=0):
        ranked = {q: "new worse good" if q <= lost else "none" if q > 20 - empty else "good bad" for q in range(1, 21)}
        return "".join(f"q{q} Q0 {d} {i} {9 - i} t\n" for q, docs in ranked.items() for i, d in enumerate(docs.split()))

    others = "q{0} 0 bad 0\n" + ("q{0} 0 new 0\nq{0} 0 worse 0\n" if judged else "")
    (search / "qrels.txt").write_text("".join(f"q{q} 0 good 1\n" + others.format(q) for q in range(1, 21)))
    (search / "groups.txt").write_text("".join(f"q{q}\tpart numbers\n" for q in range(1, 9)))
    (search / "serving.run").write_text(run(0))
    (search / "run-queries.sh").write_text(f"#!/bin/sh\ncat <<'END'\n{run(lost, empty)}END\n")
    (search / "run-queries.sh").chmod(0o755)
    done = run_job(steps, search.parent, {**env, "GITHUB_STEP_SUMMARY": str(summary)})
    assert done.pop("Gate")[0] == status and {code for code, _ in done.values()} == {0} and "Show the gate's summary" in done
    text = summary.read_text(encoding="utf-8")
    # A red job has every reason for a failure as an annotation, or else the summary's last line, and a green one none.
    said = done.get("Say why on the pull request", (0, ""))[1]
    lines = text.replace("    gate: ", "gate: ").splitlines()
    reasons = [x for x in lines if x.startswith("gate: fail: ")] or lines[-1:]
    assert said == ("" if status == 0 else "".join(f"::error::{x}\n" for x in reasons))
    assert (len(reasons) > 1) == (lost == 20 and judged)
    assert done["Show hints on the pull request"][1] == ""
    assert (lost == 3) == lines[-1].endswith("; more judged queries like these would probably not pass it")
    # A green job warns of the queries for which the candidate found nothing, and of a release that was let through.
    warned = done.get("Warn on the pull request", (0, None))[1]
    assert warned == (None if status else f"::warning::{lines[-1]}\n" if empty or let_through else "")
    assert not empty or warned.endswith("; the candidate found nothing for 1 queries that scored above 0 in the baseline run: q20\n")
    # The documents that the last line asks to judge are in the file that the run keeps.
    assert len(json.loads(done["Keep the report"][1]["report.json"])["to_judge"]) == (40 if "documents that nobody has judged" in verdict else 0)
    assert "    " + verdict in text and "    gate: group part numbers: 8 queries, " in text
    # go install writes the tag's commit into the binary, which -version prints.
    version = subprocess.run(["gate", "-version"], env=env, check=True, capture_output=True, text=True).stdout
    assert version == f"{tag}, commit {git('-C', REPO, 'rev-parse', 'HEAD')[:12]}\n"


@pytest.mark.parametrize("loss, status", [("1", 0), ("0", 3)])
def test_hints(tmp_path, installed, loss, status):
    """Each hint of the summary is a warning on the pull request, also where the job is green, and the summary's one reason no hint."""
    steps, _, env = installed
    steps = [{**s, "run": s["run"].replace("-out", f"-max-loss {loss} -out").replace("-groups search/groups.txt ", "")} if s.get("name") == "Gate" else s for s in steps]
    search = tmp_path / "repo" / "search"
    search.mkdir(parents=True)
    (search / "qrels.txt").write_text("".join(f"q{q} 0 good 5\nq{q} 0 bad 1\n" for q in range(1, 21)))
    (search / "serving.run").write_text("".join(f"q{q} Q0 good 1 9 t\nq{q} Q0 bad 2 8 t\n" for q in range(1, 21)))
    (search / "run-queries.sh").write_text("#!/bin/sh\nsed '1,2s/good/new/; 1,2s/bad/good/; 1,2s/new/bad/' search/serving.run\n")
    (search / "run-queries.sh").chmod(0o755)
    done = run_job(steps, search.parent, {**env, "GITHUB_STEP_SUMMARY": str(tmp_path / "step-summary.md")})
    assert done["Gate"][0] == status, done
    hints = ["::warning::gate hint: search/qrels.txt has no grade of 0 or below, "] + ["::warning::gate hint: -max-loss 1 accepts a loss of 1.0000 "] * (loss == "1")
    lines = done["Show hints on the pull request"][1].splitlines()
    assert len(lines) == len(hints) and all(x.startswith(h) for x, h in zip(lines, hints)), lines
    assert "gate hint: " not in done.get("Say why on the pull request", (0, ""))[1]


def test_searches_fail(tmp_path, installed):
    """Where the script of the searches fails, the steps after it say nothing of a summary that is not there."""
    steps, _, env = installed
    summary = tmp_path / "step-summary.md"
    (tmp_path / "search").mkdir()
    (tmp_path / "search" / "run-queries.sh").write_text("#!/bin/sh\necho no engine >&2\nexit 7\n")
    (tmp_path / "search" / "run-queries.sh").chmod(0o755)
    done = run_job(steps, tmp_path, {**env, "GITHUB_STEP_SUMMARY": str(summary)})
    assert done.pop("search/run-queries.sh > candidate.run") == (7, "no engine\n") and "Gate" not in done and not summary.exists()
    assert [done[name] for name in ("Say why on the pull request", "Show hints on the pull request", "Show the gate's summary")] == [(0, "")] * 3


@pytest.mark.parametrize("lost, unserved, status, verdict", [(0, 0, 0, "gate: pass: "), (30, 0, 2, "gate: fail: "), (0, 1, 0, "gate: pass: ")], ids=["passes", "fails", "production found nothing for one"])
def test_workflow_of_a_list_of_questions(tmp_path, installed, lost, unserved, status, verdict):
    """The two steps of docs/OWN-DATA.md in place of the workflow's, on 100 questions of which the candidate loses the first lost and production has none for the first unserved."""
    steps, _, env = installed
    own = {s.get("name"): s for s in yaml.safe_load(file_of("OWN-DATA.md", r"(?ms)^```yaml\n(.*?)^```$"))}
    script = next(s["run"] for s in steps if "run-queries.sh" in s.get("run", ""))
    steps = [own[s.get("name")] if s.get("name") == "Gate" or s.get("run") == script else s for s in steps]
    repo, summary = tmp_path / "repo", tmp_path / "step-summary.md"
    (repo / "search").mkdir(parents=True)

    def found(lost):
        return json.dumps({f"q{q}": [{"id": f"{q}-{i}", "text": "within 30 days" if i == 3 and q > lost else "wool"} for i in range(5)] for q in range(1, 101)})

    (repo / "judge.py").write_text(file_of("OWN-DATA.md", r"(?ms)^```python\n(import json\n.*?)^```$"), encoding="utf-8")
    (repo / "questions.json").write_text(json.dumps({f"q{q}": {"question": "?", "quotes": ["within 30 days"]} for q in range(1, 101)}))
    (repo / "serving.json").write_text(json.dumps(json.loads(found(0)) | {f"q{q}": [] for q in range(1, unserved + 1)}))
    (repo / "search" / "run-queries.sh").write_text(f"#!/bin/sh\ncat > candidate.json <<'END'\n{found(lost)}\nEND\n")
    (repo / "search" / "run-queries.sh").chmod(0o755)
    done = run_job(steps, repo, {**env, "GITHUB_STEP_SUMMARY": str(summary)})
    assert done.pop("Gate")[0] == status and {code for code, _ in done.values()} == {0}
    assert "    " + verdict in summary.read_text(encoding="utf-8") and "Recall@5" in summary.read_text(encoding="utf-8")
    assert ("::error::" + verdict in done.get("Say why on the pull request", (0, ""))[1]) == (status != 0)
    assert status or done["Warn on the pull request"][1] == ("::warning::gate: 1 queries without a result in the baseline run, scored 0\n" if unserved else "")
    # The run keeps the file that becomes serving.json with the release.
    kept = done["Keep the report"][1]
    assert json.loads(kept["report.json"])["metric"] == "recall@5" and json.loads(kept["candidate.json"]) == json.loads(found(lost))
