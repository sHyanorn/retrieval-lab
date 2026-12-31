"""Tests of the commands in docs/OWN-DATA.md that write files for the gate, run as they stand there."""

import io
import json
import os
import re
import shlex
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def execute(tmp_path, files):
    """Run the document's Python on files."""
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        block = re.search(r"(?ms)^```python\n(.*?)^```$", f.read())[1]
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return subprocess.run([sys.executable, "-c", block], cwd=tmp_path, check=False, capture_output=True, text=True)


def test_csv(tmp_path):
    files = {"run.csv": "query_id,doc_id,rank,score\nq1,d1,1,0.9\n", "qrels.csv": "query_id,doc_id,relevance\nq1,d1,1\n"}
    done = execute(tmp_path, files)
    assert done.returncode == 0, done.stderr
    assert [(tmp_path / name).read_text(encoding="utf-8") for name in ("run.txt", "qrels.txt")] == ["q1 Q0 d1 1 0.9 run\n", "q1 0 d1 1\n"]


# A second run needs no second qrels: without the file, the script writes the run and says what it did not write.
def test_without_qrels(tmp_path):
    done = execute(tmp_path, {"run.csv": "query_id,doc_id,rank,score\nq1,d1,0,0.9\n"})
    assert (done.returncode, done.stdout, done.stderr) == (0, "run.txt is written; there is no qrels.csv, so qrels.txt is not\n", "")
    assert (tmp_path / "run.txt").read_text(encoding="utf-8") == "q1 Q0 d1 0 0.9 run\n" and not (tmp_path / "qrels.txt").exists()


def test_msearch(tmp_path):
    """The two ways to save an _msearch with its queries give the same file, which keeps the queries in the order sent."""
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        text = f.read()
    queries = {"q9": "espresso", "q1": "submarine", "q5": "water coffee"}
    with open(os.path.join(REPO, "cmd", "gate", "testdata", "msearch.json"), encoding="utf-8") as f:
        answer = json.load(f)
    (tmp_path / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    (tmp_path / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    out = io.StringIO()
    exec(re.search(r"`(json\.dump\(.*?\))`", text)[1], {"json": json, "queries": queries, "answer": answer, "f": out})
    jq = subprocess.run(shlex.split(re.search(r"`(jq .*?)`", text)[1]), cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    saved = [json.loads(x, object_pairs_hook=list) for x in (out.getvalue(), jq)]
    assert saved[0] == saved[1] and dict(saved[0])["queries"] == list(queries.items()) and "responses" in dict(saved[0])
