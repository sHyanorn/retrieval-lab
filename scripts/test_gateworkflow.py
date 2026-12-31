"""The GitHub Actions workflow of docs/GATE.md, In CI, run as it is written there, with a candidate that
passes, one that fails and one of which the queries cannot tell, and with the line that lets the last through,
but not a loss that nobody has judged.

GitHub runs a step's script with bash -e, skips the steps after a failed one but for those with
if: always(), runs one with if: failure() after a failed one alone, and fails the job when a step fails;
run_job does the same and refuses a key it does not know. A bare clone of this checkout with the version's tag on HEAD stands in for GitHub, so go install
builds this commit's gate under the version that the document names.
"""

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
        if "uses" in s:  # the checkout is cwd, and Go is installed
            assert re.fullmatch(r"actions/(checkout|setup-go)@v\d+", s["uses"]), s
        elif when == "always()" or failed == (when == "failure()"):
            (cwd / "step.sh").write_text(s["run"], encoding="utf-8")
            step = subprocess.run(["bash", "-e", "step.sh"], cwd=cwd, env=env, check=False, stdout=subprocess.PIPE, text=True)
            done[s.get("name", s["run"])] = step.returncode, step.stdout
            failed = failed or step.returncode != 0
    return done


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
    (20, 0, True, True, 1, "gate: fail: searches that got much worse: 20, "),
    (20, 0, False, False, 3, "gate: cannot tell: the loss may come from documents that nobody has judged; the candidate's top 10 lacks 0 of the 20 relevant ones in the baseline's; to_judge in the report lists 40: "),
    (20, 0, False, True, 1, "gate: cannot tell: the loss may come from documents that nobody has judged; "),
    (0, 1, True, True, 0, "gate: cannot tell: the average "),
], ids=["passes", "fails", "cannot tell", "let through", "fails even so", "unjudged", "unjudged even so", "found nothing"])
def test_workflow(tmp_path, installed, lost, empty, judged, let_through, status, verdict):
    """The relevant document of the first lost queries of 20 falls from rank 1 to rank 3, below two others that the serving run lacks, judged or not, and the last empty ones find nothing."""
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
    # A red job has the summary's last line as its annotation, and a green one none.
    said = done.get("Say why on the pull request", (0, ""))[1]
    assert said == ("" if status == 0 else "::error::" + text.splitlines()[-1].removeprefix("    ") + "\n")
    # A green job warns of the queries for which the candidate found nothing.
    warned = done.get("Warn on the pull request", (0, None))[1]
    assert warned == (None if status else "::warning::" + text.splitlines()[-1].removeprefix("    ") + "\n" if empty else "")
    assert not empty or warned.endswith("; the candidate found nothing for 1 queries that scored above 0 in the baseline run: q20\n")
    assert "    " + verdict in text and "    gate: group part numbers: 8 queries, " in text
    # go install writes the tag's commit into the binary, which -version prints.
    version = subprocess.run(["gate", "-version"], env=env, check=True, capture_output=True, text=True).stdout
    assert version == f"{tag}, commit {git('-C', REPO, 'rev-parse', 'HEAD')[:12]}\n"
