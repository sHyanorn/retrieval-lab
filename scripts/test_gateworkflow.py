"""The GitHub Actions workflow of docs/GATE.md, In CI, run as it is written there, with a candidate that
passes and one that fails.

GitHub runs a step's script with bash -e, skips the steps after a failed one but for those with
if: always(), and fails the job when a step fails; run_job does the same and refuses a key it does not
know. A bare clone of this checkout with the version's tag on HEAD stands in for GitHub, so go install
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
    """Run the steps in cwd, and return the exit status of each that ran, by its name or script."""
    done, failed = {}, False
    for s in steps:
        assert set(s) <= {"uses", "with", "name", "if", "run"} and s.get("if", "always()") == "always()", s
        if "uses" in s:  # the checkout is cwd, and Go is installed
            assert re.fullmatch(r"actions/(checkout|setup-go)@v\d+", s["uses"]), s
        elif not failed or "if" in s:
            (cwd / "step.sh").write_text(s["run"], encoding="utf-8")
            code = subprocess.run(["bash", "-e", "step.sh"], cwd=cwd, env=env, check=False).returncode
            done[s.get("name", s["run"])] = code
            failed = failed or code != 0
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


@pytest.mark.parametrize("ranked, status, verdict", [("good bad", 0, "gate: pass"), ("bad worse good", 2, "gate: fail: searches that got much worse: 20, ")],
                         ids=["passes", "fails"])
def test_workflow(tmp_path, installed, ranked, status, verdict):
    steps, tag, env = installed
    search, summary = tmp_path / "repo" / "search", tmp_path / "step-summary.md"
    search.mkdir(parents=True)
    run = lambda docs: "".join(f"q{q} Q0 {d} {i} {9 - i} t\n" for q in range(1, 21) for i, d in enumerate(docs.split()))  # noqa: E731
    (search / "qrels.txt").write_text("".join(f"q{q} 0 good 1\n" for q in range(1, 21)))
    (search / "groups.txt").write_text("".join(f"q{q}\tpart numbers\n" for q in range(1, 9)))
    (search / "serving.run").write_text(run("good bad"))
    (search / "run-queries.sh").write_text(f"#!/bin/sh\ncat <<'END'\n{run(ranked)}END\n")
    (search / "run-queries.sh").chmod(0o755)
    done = run_job(steps, search.parent, {**env, "GITHUB_STEP_SUMMARY": str(summary)})
    assert done.pop("Gate") == status and set(done.values()) == {0} and "Show the gate's summary" in done
    text = summary.read_text(encoding="utf-8")
    assert "    " + verdict in text and "    gate: group part numbers: 8 queries, " in text
    # go install writes the tag's commit into the binary, which -version prints.
    version = subprocess.run(["gate", "-version"], env=env, check=True, capture_output=True, text=True).stdout
    assert version == f"{tag}, commit {git('-C', REPO, 'rev-parse', 'HEAD')[:12]}\n"
