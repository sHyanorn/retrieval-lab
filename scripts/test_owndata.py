"""Tests of the Python and the commands in docs/OWN-DATA.md that write files for the gate, run as they stand there."""

import io
import json
import os
import re
import shlex
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def execute(tmp_path, files, first="import csv", prompt=None, args=(), gate="#!/bin/sh\n", ask=None):
    """Run the document's Python that starts with first on files, with prompt as its PROMPT and ask as what its ask returns if given, and with this script as the only gate, or none."""
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        [block] = re.findall(rf"(?ms)^```python\n({first}\n.*?)^```$", f.read())
    if prompt:
        block, n = re.subn(r"(?m)^PROMPT = \{.*?\}", f"PROMPT = {prompt}", block)
        assert n == 1
    if ask:
        block, n = re.subn(r"(?m)^    sys\.exit\(\"write the call of your model into ask\"\)$", f"    return {ask}", block)
        assert n == 1
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "bin").mkdir(exist_ok=True)
    if gate:
        (tmp_path / "bin" / "gate").write_text(gate, encoding="utf-8")
        (tmp_path / "bin" / "gate").chmod(0o755)
    return subprocess.run([sys.executable, "-c", block, *args], cwd=tmp_path, env={**os.environ, "PATH": str(tmp_path / "bin")}, check=False, capture_output=True, text=True)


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
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in files.items()}, "import json\nimport re", dict.fromkeys(("serving", "candidate"), len(texts)))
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
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in (("questions", questions), ("serving", serving), ("candidate", candidate))}, "import json\nimport re", {"serving": 3, "candidate": 3})
    assert (done.returncode, done.stderr) == (0, "serving: 20 characters of passages a question; 2 questions with fewer than 3 passages; questions without a quote in the prompt: q3\n"
                                              "candidate: 18 characters of passages a question; 2 questions with fewer than 3 passages; questions without a quote in the prompt: q2, q3\n")
    written = {n: json.loads((tmp_path / (n + ".json")).read_text(encoding="utf-8")) for n in ("quotes-qrels", "serving-run", "candidate-run")}
    assert written["quotes-qrels"] == {"q1": {"answer": 1, "a": 0, "c": 0}, "q2": {"answer": 1}, "q3": {"answer": 1}}
    assert written["serving-run"] == {"q1": {"a": 0, "answer": -1, "c": -2}, "q2": {"answer": 0}, "q3": {}}
    assert written["candidate-run"] == {"q1": {"a": 0, "answer": -1, "c": -2}, "q2": {}, "q3": {}}


def runs(tmp_path, serving, candidate, prompt, code=0, **how):
    """Run it on questions whose passages have these IDs, a text for each question, those in capitals with a quote. Return what it did and the two runs."""
    found = {n: {f"q{q}": [{"id": i, "text": "within 30 days" if i.isupper() else "wool"} for i in ids] for q, ids in enumerate(each)} for n, each in (("serving", serving), ("candidate", candidate))}
    files = found | {"questions": {q: {"question": "?", "quotes": ["within 30 days"]} for q in found["serving"]}}
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in files.items()}, "import json\nimport re", prompt, **how)
    assert done.returncode == code, done.stderr
    return done, *(code or json.loads((tmp_path / (n + "-run.json")).read_text(encoding="utf-8")) for n in found)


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
    judged = json.loads((tmp_path / "quotes-qrels.json").read_text(encoding="utf-8"))
    assert judged["q0"] == {"answer": 1, **dict.fromkeys(["a", "b", "c", "d", "empty-4", "empty-5"], 0)}


# The most passages of a question are those that PROMPT names. Else a loss could hide.
@pytest.mark.parametrize("most, number", [(3, 5), (8, 3), (2, 3)], ids=["PROMPT not changed", "too many saved", "too few saved"])
def test_other_passages_than_the_prompt_takes(tmp_path, most, number):
    done, *_ = runs(tmp_path, ["abcdE"] * 2, ["abcdefgh"[:most], "a"], {"serving": 5, "candidate": number}, code=1)
    assert done.stderr.endswith(f"candidate.json has up to {most} passages for a question, and PROMPT says {number}: save the passages that go into the prompt and no others, and write their number into PROMPT\n")


def test_questions_that_a_file_lacks(tmp_path):
    files = {"questions": {q: {"question": "?", "quotes": ["wool"]} for q in ("q1", "q2", "q3")}, "serving": {"q1": [], "q2": [{"id": "a", "text": "wool"}]}}
    done = execute(tmp_path, {n + ".json": json.dumps(c) for n, c in files.items()}, "import json\nimport re", {"serving": 1, "candidate": 1})
    assert (done.returncode, done.stderr) == (1, "serving.json lacks 1 of the questions: q3; run the search on them, and write [] only where it ran and found nothing\n")


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """A script that is this checkout's gate."""
    path = tmp_path_factory.mktemp("gate") / "gate"
    subprocess.run(["go", "build", "-o", str(path), "./cmd/gate"], cwd=REPO, check=True)
    return f'#!/bin/sh\nexec "{path}" "$@"\n'


# The Python runs the gate: 4 passages against 2, where the answers of 20 of 40 questions stand last. The depth is the prompt's, and the flags cannot give another.
def test_runs_the_gate_at_the_depth_of_the_prompt(tmp_path, real):
    done, *_ = runs(tmp_path, ["Abcd"] * 20 + ["abcD"] * 20, ["Ab"] * 20 + ["ab"] * 20, {"serving": 4, "candidate": 2}, args=["-out", "report.json"], gate=real, code=2)
    assert "Recall@4 1.0000 to 0.5000" in done.stderr and done.stdout == "", done.stderr
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["verdict"] == "fail"
    assert 'gate: q21 "?": relevant documents that fell: answer from place 4 to none' in done.stderr


def test_a_depth_of_its_own_is_an_error(tmp_path, real):
    done, *_ = runs(tmp_path, ["Ab"] * 9, ["Ab"] * 9, {"serving": 2, "candidate": 2}, args=["-metric", "recall@1"], gate=real, code=1)
    assert done.stderr.splitlines()[-1] == "gate: -metric is given twice, and the last one alone would count; give it once; judge.py of docs/OWN-DATA.md gives it itself"


# json keeps the last of two questions with one number, and the first would be judged by nothing.
@pytest.mark.parametrize("name, text", [
    ("questions", '{"q1": {"question": "?", "quotes": ["wool"]}, "q2": {"question": "?", "quotes": ["wool"]}, "q1": {"question": "?", "quotes": ["x"]}}'),
    ("serving", '{"q1": [{"id": "a", "text": "wool"}], "q2": [], "q1": []}'),
    ("candidate", '{"q1": [{"id": "a", "text": "wool"}], "q2": [], "q1": []}'),
])
def test_a_question_number_twice(tmp_path, name, text):
    files = {n: json.dumps({q: {"question": "?", "quotes": ["wool"]} if n == "questions" else [{"id": "a", "text": "wool"}] for q in ("q1", "q2")}) for n in ("questions", "serving", "candidate")}
    done = execute(tmp_path, {n + ".json": t for n, t in (files | {name: text}).items()}, "import json\nimport re", {"serving": 1, "candidate": 1})
    assert (done.returncode, done.stderr.splitlines()[-1]) == (1, f'{name}.json: "q1" stands there twice, and the last one alone would count; give every question a number of its own')
    assert not (tmp_path / "quotes-qrels.json").exists()


# With one passage in each prompt most of the first places are answers. The others are judged too, so the gate does not ask for them in place of a failure.
@pytest.mark.parametrize("serving, candidate, code, verdict", [(90, 60, 2, "fail"), (60, 90, 0, "pass")], ids=["worse", "better"])
def test_a_prompt_of_one_passage(tmp_path, real, serving, candidate, code, verdict):
    first, second = (["A"] * n + ["b"] * (100 - n) for n in (serving, candidate))
    runs(tmp_path, first, [x.replace("A", "C").replace("b", "d") for x in second], {"serving": 1, "candidate": 1}, args=["-out", "report.json"], gate=real, code=code)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == verdict and report["to_judge"] == [] and report["unjudged"] == {"baseline": 0, "candidate": 0}


# The gate cannot see that the passages are of another text, since all of them are judged.
def test_no_passage_with_a_quote(tmp_path):
    done, *_ = runs(tmp_path, ["A", "B"], ["a", "b"], {"serving": 1, "candidate": 1}, code=1)
    assert done.stderr.splitlines()[-1].startswith("candidate.json: no passage holds a quote of its question, so ")


def test_without_the_gate(tmp_path):
    done, *_ = runs(tmp_path, ["A"], ["A"], {"serving": 1, "candidate": 1}, gate=None, code=1)
    assert done.stderr.splitlines()[-1].startswith("gate is not on the PATH: https://") and "Traceback" not in done.stderr, done.stderr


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
    assert run == {"a": 0, "answer": -1} and "; questions without a quote in the prompt: none\ncandidate: " in done.stderr, done.stderr


@pytest.mark.parametrize("quotes", ["free", [], [""], ["within 30 days", "€"], [30]], ids=["text", "none", "empty", "sign alone", "number"])
def test_quotes_that_would_match_anything(tmp_path, quotes):
    done, run = answers(tmp_path, quotes, "Nothing of it.")
    assert run == 1 and done.stderr == 'q1: "quotes" has to be a list of texts, each with a letter or a digit, such as ["within 30 days"]\n', done.stderr


@pytest.mark.parametrize("ids", [["a", "b", "a"], ["a", "answer", "b"]], ids=["twice", "answer"])
def test_passages_without_an_id_of_their_own(tmp_path, ids):
    done, run = answers(tmp_path, ["within 30 days"], "one", "two", "three", ids=ids)
    assert run == 1 and done.stderr == 'serving.json, q1: every passage needs an ID of its own, other than "answer", such as its document\'s with a number\n', done.stderr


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


def test_a_model_as_the_judge(tmp_path, real):
    """From the gate's own report to qrels that hold every document, one of them without a text, with the grades of a person before the model's. A file without some questions is no person's judgement of these."""
    runs = {"baseline": {f"q{q}": [{"id": "old", "text": "wool"}, {"id": "both", "text": "within 30 days"}] for q in range(12)}, "candidate": {f"q{q}": [{"id": "both", "text": "within 30 days"}, {"id": "new", "text": "cotton" if q < 11 else ""}] for q in range(12)}}
    (tmp_path / "gate").write_text(real)
    (tmp_path / "gate").chmod(0o755)
    args = ["-judge", "judge.html", "-out", "report.json"]
    for name, c in (runs | {"queries": {f"q{q}": f"how long {q}" for q in range(12)}}).items():
        (tmp_path / name).write_text(json.dumps(c))
        args += ["-" + name, name]
    assert subprocess.run([tmp_path / "gate", *args], cwd=tmp_path, check=False, capture_output=True).returncode == 3
    person = {f"q{q}": {"old": 0, "both": 1, "new": int(q == 3)} for q in range(12)}

    def judge(ask, person):
        (tmp_path / "model-qrels.json").unlink(missing_ok=True)
        (tmp_path / "model.json").unlink(missing_ok=True)
        done = execute(tmp_path, {"person.json": json.dumps(person)}, "import json\nimport os", ask=ask)
        return done, json.loads((tmp_path / "model-qrels.json").read_text()) if (tmp_path / "model-qrels.json").exists() else None

    done, qrels = judge('"1" if "30" in text and question.startswith("how long") else "0"', {q: person[q] for q in list(person)[:10]})
    assert done.returncode == 0 and qrels == {q: {"old": 0, "both": 1, "new": int(q == "q3")} for q in person}, done.stderr
    assert "12 documents" not in done.stdout and "10 documents that the candidate alone found: the model calls 0 right, you 1\n" in done.stdout
    assert done.stdout.startswith("1 of 36 documents have no text in report.json, and the model is asked all the same\n10 documents"), done.stdout
    # A model that likes what the candidate brings, or what the serving search brings, which the check lets through.
    done, qrels = judge('"0" if text == "wool" else "1"', person)
    assert qrels is None and done.stderr == "the model leans to what the candidate finds: do not use it\n"
    assert judge('"0" if text == "cotton" else "1"', person)[1] is not None
    for ask, people, says in (('"yes"', person, "q0, old: the model says 'yes', and not 0 or 1\n"), ('"0"', {"q1": person["q1"]}, "judge 50 of the questions yourself first; person.json has 1\n"), ('"0"', {}, "judge 50 of the questions yourself first; person.json has 0\n")):
        done, qrels = judge(ask, people)
        assert (qrels, done.stderr) == (None, says)
    # Stopped at an answer, it goes on from those before, and does not ask for them again.
    judge('"0" if text == "wool" else "yes"', person)
    done = execute(tmp_path, {}, "import json\nimport os", ask='"0" if text == "cotton" else "1"')
    answers = json.loads((tmp_path / "model.json").read_text())
    assert done.returncode == 0 and answers["q0"] == {"old": 0, "both": 1, "new": 0} and answers["q1"] == {"old": 1, "both": 1, "new": 0}, done.stderr
    assert done.stdout.startswith("1 grades stand in model.json from before; for another model or prompt, move it away first\n"), done.stdout
