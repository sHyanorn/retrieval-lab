"""Tests of the Python in docs/OWN-DATA.md that writes the gate's files, run as it stands there."""

import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def execute(tmp_path, files, first="import csv"):
    """Run the document's Python that starts with first on files."""
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        [block] = re.findall(rf"(?ms)^```python\n({first}\n.*?)^```$", f.read())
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


# The first passage that holds a quote is the answer, whatever its case, its line ends and its punctuation. A later one
# keeps its ID, so that the places stay, and so does one with half of the quote.
def test_answers(tmp_path):
    questions = {"q1": {"question": "?", "quotes": ["within 30 days", "a month"]}, "q2": {"question": "?", "quotes": ["退货免费"]}, "q3": {"question": "?", "quotes": ["x"]}}
    serving = {
        "q1": [{"id": "a", "text": "within 30"}, {"id": "b", "text": "Returns: within\n30 Days."}, {"id": "c", "text": "You have a month."}],
        "q2": [{"id": "d", "text": "本店退货免费。"}],
        "q3": [],
    }
    candidate = serving | {"q2": []}
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in (("questions", questions), ("serving", serving), ("candidate", candidate))}, "import json")
    assert (done.returncode, done.stdout) == (0, "serving: a quote in the passages of 2 of 3 questions\ncandidate: a quote in the passages of 1 of 3 questions\n"), done.stderr
    written = {n: json.loads((tmp_path / (n + ".json")).read_text(encoding="utf-8")) for n in ("qrels", "serving-run", "candidate-run")}
    assert written["qrels"] == {q: {"answer": 1} for q in questions}
    assert written["serving-run"] == {"q1": {"a": -1, "answer": -2, "c": -3}, "q2": {"answer": -1}, "q3": {}}
    assert written["candidate-run"] == {"q1": {"a": -1, "answer": -2, "c": -3}, "q2": {}, "q3": {}}
