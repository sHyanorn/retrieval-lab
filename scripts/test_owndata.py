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
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in files.items()}, "import json", dict.fromkeys(("serving", "candidate"), len(texts)))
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
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in (("questions", questions), ("serving", serving), ("candidate", candidate))}, "import json", {"serving": 3, "candidate": 3})
    assert (done.returncode, done.stdout) == (0, "serving: questions without a quote in the prompt: q3\ncandidate: questions without a quote in the prompt: q2, q3\n"), done.stderr
    written = {n: json.loads((tmp_path / (n + ".json")).read_text(encoding="utf-8")) for n in ("qrels", "serving-run", "candidate-run")}
    assert written["qrels"] == {q: {"answer": 1} for q in questions}
    assert written["serving-run"] == {"q1": {"a": 0, "answer": -1, "c": -2}, "q2": {"answer": 0}, "q3": {}}
    assert written["candidate-run"] == {"q1": {"a": 0, "answer": -1, "c": -2}, "q2": {}, "q3": {}}


def runs(tmp_path, serving, candidate, prompt):
    """Run it on questions whose passages have these IDs, a text for each question, those in capitals with a quote. Return what it did and the two runs."""
    found = {n: {f"q{q}": [{"id": i, "text": "within 30 days" if i.isupper() else "wool"} for i in ids] for q, ids in enumerate(each)} for n, each in (("serving", serving), ("candidate", candidate))}
    files = found | {"questions": {q: {"question": "?", "quotes": ["within 30 days"]} for q in found["serving"]}}
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in files.items()}, "import json", prompt)
    return done, *(done.returncode or json.loads((tmp_path / (n + "-run.json")).read_text(encoding="utf-8")) for n in found)


# The gate passes the same documents in any order. Another passage with a quote is another document where one stays.
@pytest.mark.parametrize("candidate, same", [("edBcA", True), ("AcCde", False), ("CcBde", False)], ids=["turned", "second", "first"])
def test_the_same_passages_have_the_same_names(tmp_path, candidate, same):
    done, serving, other = runs(tmp_path, ["AcBde"], [candidate], {"serving": 5, "candidate": 5})
    assert "answer" in other["q0"] and (set(serving["q0"]) == set(other["q0"])) == same, done.stderr


# A shorter prompt is filled for the places that it lacks, whatever a question found, unless it found nothing.
def test_a_prompt_of_fewer_passages(tmp_path):
    done, serving, candidate = runs(tmp_path, ["abcdE"] * 3, ["aBc", "a", ""], {"serving": 5, "candidate": 3})
    assert serving["q0"] == {"a": 0, "b": -1, "c": -2, "d": -3, "answer": -4}, done.stderr
    assert candidate == {"q0": {"a": 0, "answer": -1, "c": -2, "empty-4": -3, "empty-5": -4}, "q1": {"a": 0, "empty-4": -1, "empty-5": -2}, "q2": {}}


# The most passages of a question are those that PROMPT names. Else a loss could hide.
@pytest.mark.parametrize("most, number", [(3, 5), (8, 3), (2, 3)], ids=["PROMPT not changed", "too many saved", "too few saved"])
def test_other_passages_than_the_prompt_takes(tmp_path, most, number):
    done, *_ = runs(tmp_path, ["abcdE"] * 2, ["abcdefgh"[:most], "a"], {"serving": 5, "candidate": number})
    assert (done.returncode, done.stderr) == (1, f"candidate.json has up to {most} passages for a question, and PROMPT says {number}: save the passages that go into the prompt and no others, and write their number into PROMPT\n")


# The document's command takes the depth from the Python: 4 passages against 2, where the answers of 20 of 40 questions stand last.
def test_command_judges_at_the_depth_of_the_prompt(tmp_path):
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        [command] = re.findall(r"(?m)^gate -metric .*$", f.read())
    subprocess.run(["go", "build", "-o", str(tmp_path / "gate"), "./cmd/gate"], cwd=REPO, check=True)
    done, *_ = runs(tmp_path, ["Abcd"] * 20 + ["abcD"] * 20, ["Ab"] * 20 + ["ab"] * 20, {"serving": 4, "candidate": 2})
    assert done.returncode == 0, done.stderr
    judged = subprocess.run(["bash", "-c", command], cwd=tmp_path, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}, check=False, capture_output=True, text=True)
    assert judged.returncode == 2 and "Recall@4 1.0000 to 0.5000" in judged.stderr, judged.stderr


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
