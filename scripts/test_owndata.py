"""Tests of the Python in docs/OWN-DATA.md that writes TREC files, run as it stands there."""

import os
import re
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
