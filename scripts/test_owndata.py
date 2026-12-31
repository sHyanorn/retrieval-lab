"""Tests of the Python in docs/OWN-DATA.md that writes the gate's files, run as it stands there."""

import json
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def execute(tmp_path, files, first="import csv", prompt=None):
    """Run the document's Python that starts with first on files, with prompt as its PROMPT if given."""
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        [block] = re.findall(rf"(?ms)^```python\n({first}\n.*?)^```$", f.read())
    if prompt:
        block, n = re.subn(r"(?m)^PROMPT = \{.*?\}", f"PROMPT = {prompt}", block)
        assert n == 1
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


def answers(tmp_path, quotes, *texts, ids=None):
    """Run it on one question with these quotes, and these passages for both searches."""
    found = {"q1": [{"id": i, "text": t} for i, t in zip(ids or "abcdef", texts)]}
    files = {"questions": {"q1": {"question": "?", "quotes": quotes}}, "serving": found, "candidate": found}
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in files.items()}, "import json")
    return done, done.returncode or json.loads((tmp_path / "serving-run.json").read_text(encoding="utf-8"))["q1"]


# One passage that holds a quote is the answer. Another keeps its ID, so that the places stay.
def test_answers(tmp_path):
    questions = {"q1": {"question": "?", "quotes": ["within 30 days", "a month"]}, "q2": {"question": "?", "quotes": ["退货免费"]}, "q3": {"question": "?", "quotes": ["x"]}}
    serving = {
        "q1": [{"id": "a", "text": "within 30"}, {"id": "b", "text": "Returns: **within**\n30 Days."}, {"id": "c", "text": "You have a month."}],
        "q2": [{"id": "d", "text": "本店退货免费。"}],
        "q3": [],
    }
    candidate = serving | {"q2": []}
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in (("questions", questions), ("serving", serving), ("candidate", candidate))}, "import json")
    assert (done.returncode, done.stdout) == (0, "serving: questions without a quote in the prompt: q3\ncandidate: questions without a quote in the prompt: q2, q3\njudge with -metric recall@5\n"), done.stderr
    written = {n: json.loads((tmp_path / (n + ".json")).read_text(encoding="utf-8")) for n in ("qrels", "serving-run", "candidate-run")}
    assert written["qrels"] == {q: {"answer": 1} for q in questions}
    assert written["serving-run"] == {"q1": {"a": 0, "answer": -1, "c": -2}, "q2": {"answer": 0}, "q3": {}}
    assert written["candidate-run"] == {"q1": {"a": 0, "answer": -1, "c": -2}, "q2": {}, "q3": {}}


def runs(tmp_path, serving, candidate, prompt=None):
    """The two runs of one question whose passages have these IDs, those in capitals with a quote, and what it printed."""
    found = {n: {"q1": [{"id": i, "text": "within 30 days" if i.isupper() else "wool"} for i in ids]} for n, ids in (("serving", serving), ("candidate", candidate))}
    files = found | {"questions": {"q1": {"question": "?", "quotes": ["within 30 days"]}}}
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in files.items()}, "import json", prompt)
    assert done.returncode == 0, done.stderr
    return *(json.loads((tmp_path / (n + "-run.json")).read_text(encoding="utf-8"))["q1"] for n in found), done.stdout


# The gate passes the same documents in any order. Another passage with a quote is another document where one stays.
@pytest.mark.parametrize("candidate, same", [("edBcA", True), ("AcCde", False), ("CcBde", False)], ids=["turned", "second", "first"])
def test_the_same_passages_have_the_same_names(tmp_path, candidate, same):
    serving, other, _ = runs(tmp_path, "AcBde", candidate)
    assert "answer" in other and (set(serving) == set(other)) == same


# Only what goes into the prompt counts, and a shorter prompt is filled for the places that it lacks. A search that saved less than its prompt takes stays short.
@pytest.mark.parametrize("saved, run", [
    ("abcD", {"a": 0, "b": -1, "c": -2, "empty-4": -3, "empty-5": -4}),
    ("aBcD", {"a": 0, "answer": -1, "c": -2, "empty-4": -3, "empty-5": -4}),
    ("aB", {"a": 0, "answer": -1, "empty-4": -2, "empty-5": -3}),
    ("", {}),
], ids=["below the prompt", "in the prompt", "cut", "nothing found"])
def test_a_prompt_of_fewer_passages(tmp_path, saved, run):
    serving, candidate, out = runs(tmp_path, "abcdEF", saved, {"serving": 5, "candidate": 3})
    assert serving == {"a": 0, "b": -1, "c": -2, "d": -3, "answer": -4} and candidate == run
    assert out.endswith("\njudge with -metric recall@5\n")


@pytest.mark.parametrize("quote, without, holds", [
    ("port 80", "It listens on port 8080.", "It listens on port 80."),
    ("port 80", "It is an airport 80 km away.", "(port 80)"),
    ("x < 5", "It stops where x > 5.", "It stops where x<5."),
    ("costs $80", "It costs $80.50.", "It costs $80, no more."),
    ("version 1.5", "Since version 15 and version 1.5.2", "Since version 1.5."),
    ("1 5", "15", "1\n5"),
    ("порт 80", "порт 8080", "Порт 80"),
    ("3天内", "可在30天内退货, 或13天内", "可在 3 天内退货"),
    ("退货免费", "退货不免费", "本店退货\n免费。"),
], ids=["longer number", "longer word", "sign", "decimals", "point", "space", "Cyrillic", "Chinese number", "Chinese"])
def test_words_of_a_quote(tmp_path, quote, without, holds):
    done, run = answers(tmp_path, [quote], without, holds)
    assert run == {"a": 0, "answer": -1} and "serving: questions without a quote in the prompt: none\n" in done.stdout, done.stderr


@pytest.mark.parametrize("quotes", ["free", [], [""], ["within 30 days", "€"], [30]], ids=["text", "none", "empty", "sign alone", "number"])
def test_quotes_that_would_match_anything(tmp_path, quotes):
    done, run = answers(tmp_path, quotes, "Nothing of it.")
    assert run == 1 and done.stderr == 'q1: "quotes" has to be a list of texts, each with a letter or a digit, such as ["within 30 days"]\n', done.stderr


@pytest.mark.parametrize("ids", [["a", "b", "a"], ["a", "answer", "b"]], ids=["twice", "answer"])
def test_passages_without_an_id_of_their_own(tmp_path, ids):
    done, run = answers(tmp_path, ["within 30 days"], "one", "two", "three", ids=ids)
    assert run == 1 and done.stderr == 'serving.json, q1: every passage needs an ID of its own, other than "answer", such as its document\'s with a number\n', done.stderr
