"""Tests of the Python in docs/OWN-DATA.md that writes TREC files, run as it stands there."""

import json
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The answers of Elasticsearch 9.2.0 to an _msearch of three searches: in the first the second search finds
# nothing, and in the other it does not parse and the third names an index that is not there.
MSEARCH = os.path.join(REPO, "scripts", "testdata", "msearch.json")
FAILED = os.path.join(REPO, "scripts", "testdata", "msearch-failed.json")


def execute(tmp_path, which, files):
    """Run the document's Python block number which on files."""
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        block = re.findall(r"(?ms)^```python\n(.*?)^```$", f.read())[which]
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return subprocess.run([sys.executable, "-c", block], cwd=tmp_path, check=False, capture_output=True, text=True)


def convert(tmp_path, which, files):
    """Run it, and return the TREC files it writes."""
    done = execute(tmp_path, which, files)
    assert done.returncode == 0, done.stderr
    return [(tmp_path / name).read_text(encoding="utf-8") for name in ("run.txt", "qrels.txt")]


def test_json(tmp_path):
    run = {"q1": {"d1": 0.9, "d2": 0.5}, "q2": {}}
    assert convert(tmp_path, 0, {"run.json": json.dumps(run), "qrels.json": '{"q1": {"d1": 1}}'}) == [
        "q1 Q0 d1 0 0.9 run\nq1 Q0 d2 0 0.5 run\nq2 Q0 none 0 0 run\n", "q1 0 d1 1\n"]


def test_msearch(tmp_path):
    with open(MSEARCH, encoding="utf-8") as f:
        answer = f.read()
    queries = {"q9": "espresso", "q1": "submarine", "q5": "water coffee"}
    run, _ = convert(tmp_path, 0, {"run.json": answer, "queries.json": json.dumps(queries), "qrels.json": "{}"})
    lines = [line.split() for line in run.splitlines()]
    want = [[q, h["_id"], str(h["_score"])] for q, r in zip(queries, json.loads(answer)["responses"]) for h in r["hits"]["hits"]]
    want.insert(1, ["q1", "none", "0"])
    assert [[f[0], f[2], f[4]] for f in lines] == want and len(want) == 4
    # A shard that is skipped, as it can hold no result, is one of the successful ones: these answers of OpenSearch 2.19.3 and Elasticsearch 8.18.0 are whole.
    whole = json.loads(answer)
    whole["responses"][0]["_shards"] = {"total": 4, "successful": 4, "skipped": 3, "failed": 0}
    whole["responses"][1]["_shards"] = {"total": 4, "successful": 4, "skipped": 4, "failed": 0}
    assert convert(tmp_path, 0, {"run.json": json.dumps(whole), "queries.json": json.dumps(queries), "qrels.json": "{}"})[0] == run


def test_msearch_with_a_failed_search(tmp_path):
    with open(FAILED, encoding="utf-8") as f:
        answer = json.load(f)
    queries = {"q9": "espresso", "q1": "coffee (hot", "q5": "water"}
    done = execute(tmp_path, 0, {"run.json": json.dumps(answer), "queries.json": json.dumps(queries), "qrels.json": "{}"})
    assert (done.returncode, done.stderr) == (1, "query q1 failed: Failed to parse query [coffee (hot]\n")
    # An engine that names no root cause gives its reason beside it.
    error = answer["responses"][1]["error"]
    for answer["responses"][1]["error"] in ({**error, "root_cause": []}, {k: v for k, v in error.items() if k != "root_cause"}):
        done = execute(tmp_path, 0, {"run.json": json.dumps(answer), "queries.json": json.dumps(queries), "qrels.json": "{}"})
        assert done.stderr == "query q1 failed: all shards failed\n" and not (tmp_path / "run.txt").exists()


# The engine calls a search a success that found only what some of the shards or clusters hold. With such a serving run a worse candidate passes.
# Where one of four shards is not assigned, OpenSearch 2.19.3 gives none as failed and Elasticsearch 8.18.0 gives one, with others skipped or not.
@pytest.mark.parametrize("part", [{"timed_out": True},
                                  *({"_shards": {"total": 4, "successful": 3, "skipped": s, "failed": f}} for s in (0, 2) for f in (0, 1)),
                                  *({"_clusters": {"total": 2, "successful": 1, "skipped": 0, k: 1}} for k in ("skipped", "partial", "failed"))])
def test_msearch_with_a_part_of_the_results(tmp_path, part):
    with open(MSEARCH, encoding="utf-8") as f:
        answer = json.load(f)
    answer["responses"][2].update(part)
    done = execute(tmp_path, 0, {"run.json": json.dumps(answer), "queries.json": '{"q9": "", "q1": "", "q5": ""}'})
    assert (done.returncode, done.stderr) == (1, "query q5 has only a part of its results, as it timed out or not every shard and cluster answered: send it again once they all do\n")
    assert not (tmp_path / "run.txt").exists()


def test_csv(tmp_path):
    files = {"run.csv": "query_id,doc_id,rank,score\nq1,d1,1,0.9\n", "qrels.csv": "query_id,doc_id,relevance\nq1,d1,1\n"}
    assert convert(tmp_path, 1, files) == ["q1 Q0 d1 1 0.9 run\n", "q1 0 d1 1\n"]


# A second run needs no second qrels: without the file, a script writes the run and says what it did not write.
@pytest.mark.parametrize("which, run, qrels", [(0, {"run.json": '{"q1": {"d1": 0.9}}'}, "qrels.json"),
                                               (1, {"run.csv": "query_id,doc_id,rank,score\nq1,d1,0,0.9\n"}, "qrels.csv")])
def test_without_qrels(tmp_path, which, run, qrels):
    done = execute(tmp_path, which, run)
    assert (done.returncode, done.stdout, done.stderr) == (0, f"run.txt is written; there is no {qrels}, so qrels.txt is not\n", "")
    assert (tmp_path / "run.txt").read_text(encoding="utf-8") == "q1 Q0 d1 0 0.9 run\n" and not (tmp_path / "qrels.txt").exists()
