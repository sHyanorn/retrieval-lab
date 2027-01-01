"""The page of gate -judge in a browser, without a window: its buttons and keys, the file that it saves, what it keeps
when it is opened again, and texts that are HTML.

Each open appends a script to a copy of the page, which acts as a person would and leaves what it saw in the title.
Chrome is GitHub's own on its runners; CHROME names another.
"""

import html
import json
import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = os.environ.get("CHROME") or shutil.which("google-chrome") or "/opt/pw-browsers/chromium"
NASTY = "</script><script>document.body.remove()</script><!-- <b id=bold>bold</b> <img src='https://example.com/x.png' onerror='document.body.remove()'>\n  second line & \u2028 DATA"
# What a person sees, and the file that the last save gave.
ACT = """<script>
const saved = [], seen = [];
HTMLAnchorElement.prototype.click = function () { saved.push([this.download, fetched(this.href)]); };
const blobs = {}, make = URL.createObjectURL;
URL.createObjectURL = blob => { const url = make(blob); blobs[url] = blob; return url; };
const fetched = url => blobs[url].text();
const look = () => seen.push(Object.fromEntries(["question", "text", "document", "progress", "warning", "note"].map(id => [id, $(id).hidden ? "" : $(id).textContent])));
const press = key => document.dispatchEvent(new KeyboardEvent("keydown", { key, cancelable: true }));
const asks = () => !dispatchEvent(new Event("beforeunload", { cancelable: true }));
(async () => {
  look();
  %s
  look();
  document.title = JSON.stringify({ seen, asks: asks(), elements: document.querySelectorAll("main *").length,
    saved: await Promise.all(saved.map(async ([name, text]) => [name, JSON.parse(await text)])) });
})();
</script>"""


@pytest.fixture(scope="module")
def gate(tmp_path_factory):
    path = tmp_path_factory.mktemp("gate") / "gate"
    subprocess.run(["go", "build", "-o", str(path), "./cmd/gate"], cwd=REPO, check=True)
    return path


def page(tmp_path, gate, name, texts, questions=("q1", "q2"), qrels=None):
    """The page of two runs that hold these texts for each question, one document of each in both."""
    files = {"queries": {q: f"{q}? {NASTY}" for q in questions},
             "baseline": {q: [{"id": f"{q}-{i}", "text": t} for i, t in enumerate(texts)] for q in questions},
             "candidate": {q: [{"id": f"{q}-0", "text": texts[0]}] for q in questions}}
    args = [str(gate), "-judge", str(tmp_path / name)]
    for kind, content in (files | ({"qrels": qrels} if qrels else {})).items():
        (tmp_path / f"{name}-{kind}.json").write_text(json.dumps(content), encoding="utf-8")
        args += [f"-{kind}", str(tmp_path / f"{name}-{kind}.json")]
    assert subprocess.run(args, check=False, capture_output=True).returncode == 3
    return tmp_path / name


def visit(path, act="", keeps=True):
    """Open the page in one profile for the whole test, act, and return what was seen and saved. keeps is whether the browser has storage."""
    copy = path.with_suffix(".acted.html")
    text = path.read_text(encoding="utf-8")
    if not keeps:
        text = text.replace('"use strict";', '"use strict"; Object.defineProperty(window, "localStorage", { get() { throw new Error("denied"); } });', 1)
    copy.write_text(text.replace("</body>", ACT % act + "</body>"), encoding="utf-8")
    done = subprocess.run([CHROME, "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={path.parent / 'profile'}", "--virtual-time-budget=5000", "--dump-dom", copy.as_uri()],
                          check=True, capture_output=True, text=True, encoding="utf-8", timeout=60)
    return json.loads(html.unescape(re.search(r"(?s)<title>(.*?)</title>", done.stdout)[1]))


def test_judges_by_keys_and_buttons(tmp_path, gate):
    """One question of two is judged to its end, then the other. Only whole questions are in the file."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    grade = "press($('text').textContent === 'right' ? '1' : '0');"
    half = visit(path, f"{grade} {grade} $('yes').click(); save();")
    assert half["seen"][1]["progress"] == "1 of 2 questions done. Question 2, document 2 of 2"
    [[name, qrels]] = half["saved"]
    [q] = qrels
    assert name == "qrels.json" and qrels == {q: {f"{q}-0": 1, f"{q}-1": 0}}
    assert half["seen"][1]["warning"].startswith("Saved without the 1 questions that are not done.") and half["asks"]
    # Opened again it goes on where it was, and back changes a grade.
    whole = visit(path, "$('no').click(); press('ArrowLeft'); press('ArrowLeft'); press('0'); press('0'); save();")
    assert whole["seen"][0]["progress"] == half["seen"][1]["progress"] and whole["seen"][1]["question"] == "All are judged. Save qrels.json."
    other = {"q1": "q2", "q2": "q1"}[q]
    assert whole["saved"][0][1] == {q: {f"{q}-0": 1, f"{q}-1": 0}, other: {f"{other}-0": 0, f"{other}-1": 0}} and not whole["asks"]


def test_texts_are_shown_and_not_run(tmp_path, gate):
    seen = visit(page(tmp_path, gate, "a.html", [NASTY], questions=("q1",)))
    first = seen["seen"][0]
    assert (first["question"], first["text"]) == (f"q1? {NASTY}", NASTY) and seen["elements"] == 3 and first["note"] == ""


def test_each_page_has_its_own_grades(tmp_path, gate):
    """Two pages in one browser, of which the second has another text for a document."""
    one, two = page(tmp_path, gate, "a.html", ["right", "wrong"]), page(tmp_path, gate, "b.html", ["right", "other"])
    visit(one, "press('1'); press('1'); press('1');")
    assert visit(two)["seen"][0]["progress"].startswith("0 of 2 questions done. Question 1, document 1 ")
    assert visit(one)["seen"][0]["progress"].startswith("1 of 2 questions done. Question 2, document 2 ")


def test_a_browser_that_keeps_nothing(tmp_path, gate):
    """It says so at once, asks before it closes, and goes on from the file."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    before = visit(path, "press('1'); press('1'); press('1');", keeps=False)
    assert before["seen"][0]["warning"].startswith("This browser does not keep your grades.") and before["asks"]
    [[_, qrels]] = visit(path, "press('1'); press('0'); save();", keeps=False)["saved"]
    after = visit(path, f"await load({{ target: {{ files: [new Blob([{json.dumps(json.dumps(qrels))}])] }} }});", keeps=False)["seen"]
    assert after[0]["progress"].startswith("0 of 2") and after[1]["progress"].startswith("1 of 2 questions done. Question 2, document 1 ")


def test_the_grades_of_before_stay(tmp_path, gate):
    """The next page has the questions without a judgement, and its file the old ones too."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"], questions=("q1", "q2", "q3"), qrels={"q1": {"q1-0": 1, "q1-1": 0, "old": 2}})
    done = visit(path, "press('1'); press('1'); press('1'); press('1'); save();")
    [[_, qrels]] = done["saved"]
    assert ", and the highest in your qrels is 2, " in done["seen"][0]["note"]
    assert qrels == {"q1": {"q1-0": 1, "q1-1": 0, "old": 2}, "q2": {"q2-0": 1, "q2-1": 1}, "q3": {"q3-0": 1, "q3-1": 1}}
