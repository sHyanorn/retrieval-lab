"""The page of gate -judge in a browser, without a window: its buttons and keys, the file that it saves, what it keeps
when it is opened again, and texts that are HTML.

Each open appends a script to a copy of the page, which acts as a person would and leaves what it saw in the title.
The browser is Chrome, GitHub's own on its runners, or another one at CHROME. With BROWSER=firefox or BROWSER=webkit it
is one of these, through geckodriver or WebKitWebDriver, which needs a display, as xvfb-run gives. One browser runs for a
whole test, since one that ends may not have written down yet what a page kept.
"""

import html
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = os.environ.get("CHROME") or shutil.which("google-chrome") or "/opt/pw-browsers/chromium"
BROWSER = os.environ.get("BROWSER", "chrome")
DRIVERS = {
    "firefox": ("geckodriver", {"moz:firefoxOptions": {"args": ["-headless"], **({"binary": os.environ["FIREFOX"]} if "FIREFOX" in os.environ else {})}}),
    "webkit": ("WebKitWebDriver", {"webkitgtk:browserOptions": {"binary": "/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/MiniBrowser", "args": ["--automation"]}}),
}
NASTY = "</script><script>document.body.remove()</script><!-- <b id=bold>bold</b> <img src='https://example.com/x.png' onerror='document.body.remove()'>\n  second line & \u2028 DATA"
ABOVE_1 = " The file has grades above 1, and this page gives 0 and 1 alone, so by nDCG a good document that is judged here counts for less."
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
  while (!$("yes").onclick) await new Promise(r => setTimeout(r, 10));
  look();
  %s
  look();
  document.title = JSON.stringify({ seen, asks: asks(), elements: document.querySelectorAll("main *").length,
    saved: await Promise.all(saved.map(async ([name, text]) => [name, JSON.parse(await text)])) }).replaceAll("  ", " \\\\u0020"); // Chrome's list makes two spaces one
})();
</script>"""


def call(url, body=None, method=None):
    """One request to a driver of the W3C's WebDriver."""
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, {"Content-Type": "application/json"}, method=method), timeout=60) as r:
        return json.load(r)["value"]


def ask(what, method="GET"):
    """One request to Chrome's own list of tabs."""
    with urllib.request.urlopen(urllib.request.Request(f"{WINDOW}/json/{what}", method=method), timeout=60) as r:
        return r.read()


def until(what):
    """What it gives as soon as that is true."""
    for _ in range(300):
        if got := what():
            return got
        time.sleep(0.1)
    raise TimeoutError


@pytest.fixture(autouse=True)
def session(monkeypatch, tmp_path):
    """One browser for a test, in which it keeps what the pages store."""
    if BROWSER == "chrome":
        profile = tmp_path / "profile"
        chrome = subprocess.Popen([CHROME, "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={profile}", "--remote-debugging-port=0", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port = until(lambda: (profile / "DevToolsActivePort").exists() and (profile / "DevToolsActivePort").read_text().split("\n")[0])
            monkeypatch.setitem(globals(), "WINDOW", f"http://127.0.0.1:{port}")
            yield
        finally:
            chrome.terminate()
            chrome.wait()
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command, options = DRIVERS[BROWSER]
    driver = subprocess.Popen([command, f"--port={port}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}/session"
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        window = f"{base}/{call(base, {'capabilities': {'alwaysMatch': options}})['sessionId']}"
        monkeypatch.setitem(globals(), "WINDOW", window)
        yield
        call(window, method="DELETE")
    finally:
        driver.terminate()
        driver.wait()


def open_tab(url):
    if BROWSER == "chrome":
        return json.loads(ask("new?" + url.replace("#", "%23"), "PUT"))["id"]
    tab = call(WINDOW + "/window/new", {"type": "tab"})["handle"]
    call(WINDOW + "/window", {"handle": tab})
    call(WINDOW + "/url", {"url": url})
    return tab


def says(tab):
    """The title of the page in a tab."""
    if BROWSER == "chrome":
        return html.unescape(next(t["title"] for t in json.loads(ask("list")) if t["id"] == tab))
    call(WINDOW + "/window", {"handle": tab})
    return call(WINDOW + "/execute/sync", {"script": "return document.querySelector('title').textContent", "args": []})


def saw(tab):
    """What the script in a tab leaves in the title once it is done."""
    return json.loads(until(lambda: (said := says(tab)).startswith("{") and said))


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
    """Open the page in a tab, act, and return what was seen and saved. keeps is whether the browser has storage."""
    copy = path.with_suffix(".acted.html")
    text = path.read_text(encoding="utf-8")
    if not keeps:
        text = text.replace('"use strict";', '"use strict"; Object.defineProperty(window, "localStorage", { get() { throw new Error("denied"); } });', 1)
    copy.write_text(text.replace("</body>", ACT % act + "</body>"), encoding="utf-8")
    return saw(open_tab(copy.as_uri()))


def two_tabs(path, first, second):
    """Open the page in two tabs of one browser. At SECOND the first waits until the second, opened then, has acted. Return what each saw and saved."""
    wait = "await new Promise(done => { onstorage = e => { if (e.key === 'second') done(); }; document.title = 'first'; });"  # browsers slow the timers of a tab behind another
    act = f"if (location.hash === '#1') {{ {first.replace('SECOND', wait)} }} else {{ {second} localStorage.setItem('second', 1); }}"
    copy, tabs = path.with_suffix(".acted.html"), []
    copy.write_text(path.read_text(encoding="utf-8").replace("</body>", ACT % act + "</body>"), encoding="utf-8")
    for n in (1, 2):
        tabs.append(open_tab(f"{copy.as_uri()}#{n}"))
        until(lambda: says(tabs[0]) == "first" or says(tabs[-1]).startswith("{"))
    return [saw(tab) for tab in tabs]


def choose(tab, path):
    """Choose a file in a tab of Chrome as a person does: of the same path again the browser tells the page nothing. Speaks the debugging interface over its WebSocket."""
    with socket.create_connection(("127.0.0.1", int(WINDOW.rsplit(":", 1)[1])), timeout=60) as s, s.makefile("rb") as answers:
        s.sendall(f"GET /devtools/page/{tab} HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {'A' * 22}==\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        while answers.readline().strip():
            pass

        def do(method, **params):
            text = json.dumps({"id": 1, "method": method, "params": params}).encode()
            s.sendall(b"\x81\xfe" + len(text).to_bytes(2, "big") + bytes(4) + text)  # one text of 126 bytes or more, under a mask of zeros
            length = answers.read(2)[1]
            answer = json.loads(answers.read(int.from_bytes(answers.read(2), "big") if length == 126 else length))
            assert "error" not in answer, answer
            return answer["result"]

        found = do("Runtime.evaluate", expression="document.getElementById('load')", objectGroup="the file input of the page, and nothing else")
        do("DOM.setFileInputFiles", files=[str(path)], objectId=found["result"]["objectId"])


def load(content):
    """What loads a file with this content, JSON or a text."""
    text = content if isinstance(content, str) else json.dumps(content)
    return f"await load({{ target: {{ files: [new Blob([{json.dumps(text)}])] }} }});"


def test_judges_by_keys_and_buttons(tmp_path, gate):
    """One question of two is judged to its end, then the other. Only whole questions are in the file."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    grade = "press($('text').textContent === 'right' ? '1' : '0');"
    half = visit(path, f"{grade} {grade} $('yes').click(); save();")
    assert half["seen"][1]["progress"] == "1 of 2 questions done. Question 2, document 2 of 2"
    [[name, qrels]] = half["saved"]
    [q] = qrels
    assert name == "qrels.json" and qrels == {q: {f"{q}-0": 1, f"{q}-1": 0}}
    assert half["seen"][1]["warning"].startswith("Saved without the new grades of 1 questions that are not done.") and half["asks"]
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
    after = visit(path, load(qrels), keeps=False)["seen"]
    assert after[0]["progress"].startswith("0 of 2") and after[1]["progress"].startswith("1 of 2 questions done. Question 2, document 1 ")
    assert after[1]["warning"] == "Took 2 grades for this page from the file, and keeps 0 more for the file that you save. This browser does not keep them, so load the file again when you open the page again."


def test_two_tabs(tmp_path, gate):
    """The second tab goes on where the first is, changes one of its grades, judges on and loads a file. Back in the first, which shows a document that the second has judged, a press keeps what both have. The later grade of a document counts, in the first tab too."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"], questions=("q1", "q2", "q3"))
    first, second = two_tabs(
        path,
        "press('1'); press('1'); SECOND press('0'); look(); press('ArrowLeft'); press('0'); seen.push(cards.map(c => c.d.id), JSON.parse(localStorage.getItem(key))); save();",
        "press('ArrowLeft'); press('0'); press('1'); press('0'); press('1');" + load({"q9": {"z": 1}}))
    assert [second["seen"][n]["progress"] for n in (0, 1)] == ["1 of 3 questions done. Question 2, document 1 of 2", "2 of 3 questions done. Question 3, document 2 of 2"]
    _, back, order, kept, _ = first["seen"]
    assert kept == [[1, 0, 0, 0, 0, None], {"q9": {"z": 1}}]
    assert back["progress"] == "2 of 3 questions done. Question 3, document 2 of 2"
    grades = dict(zip(order[:4], kept[0]))
    assert first["saved"][0][1] == {"q9": {"z": 1}} | {q: {d: g for d, g in grades.items() if d.startswith(q)} for q in {d[:2] for d in grades}}


@pytest.mark.parametrize("act", ["save();", "press('ArrowLeft');", load({"q8": {"y": 1}})], ids=["saves", "goes back", "loads a file"])
def test_a_tab_that_does_something_else_first(tmp_path, gate, act):
    """Whatever the first tab does after the second has judged, it has the grades of both, shows how many are done and keeps them all."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    first, _ = two_tabs(path, f"press('1'); SECOND {act} look(); save(); seen.push(JSON.parse(localStorage.getItem(key))[0]);", "press('0'); press('1'); press('0');")
    _, then, kept, _ = first["seen"]
    assert kept == [1, 0, 1, 0] and then["progress"].startswith("2 of 2 questions done")
    assert all(len(saved[q]) == 2 for _, saved in first["saved"] for q in ("q1", "q2"))


def test_asks_for_the_grades_late(tmp_path, gate):
    """Asked as the page loads, Chrome now and then answers with nothing and drops what the page keeps from then on."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    path.write_text(path.read_text(encoding="utf-8").replace('"use strict";', '"use strict"; const kept = localStorage, loaded = performance.now(), asked = []; Object.defineProperty(window, "localStorage", { get() { asked.push(performance.now() - loaded); return kept; } });', 1), encoding="utf-8")
    assert visit(path, "seen.push(asked[0]);")["seen"][1] >= 99


def test_a_browser_that_is_full(tmp_path, gate):
    """Where the browser stops to keep grades on the way, what it kept before does not come back over the later ones."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    done = visit(path, "press('1'); Storage.prototype.setItem = () => { throw new Error('full'); }; press('0'); press('ArrowLeft'); press('1'); press('0'); press('1'); save(); seen.push(cards.map(c => c.d.id));")
    order = done["seen"][1]
    assert {d: g for docs in done["saved"][0][1].values() for d, g in docs.items()} == dict(zip(order, [1, 1, 0, 1]))


def test_the_grades_of_before_stay(tmp_path, gate):
    """The next page has the questions without a judgement, and its file the old ones too."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"], questions=("q1", "q2", "q3"), qrels={"q1": {"q1-0": 1, "q1-1": 0, "old": 2}})
    done = visit(path, "press('1'); press('1'); press('1'); press('1'); save();")
    [[_, qrels]] = done["saved"]
    assert ", and the highest in your qrels is 2, " in done["seen"][0]["note"]
    assert qrels == {"q1": {"q1-0": 1, "q1-1": 0, "old": 2}, "q2": {"q2-0": 1, "q2-1": 1}, "q3": {"q3-0": 1, "q3-1": 1}}


@pytest.mark.parametrize("text", ['{"q1": {"q1-0": 1}, "q2": {"q2-0": 1}, "q1": {"x": 1}}', '{"q1": {"q1-0": 1, "x\\\\\\"": 0, "q1-0": 0}}'], ids=["a question", "a document"])
def test_a_name_twice(tmp_path, gate, text):
    """JSON.parse keeps the last, and the grades of the first would be lost. The gate stops at the file too, and the page takes nothing from it."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    done = visit(path, load(text) + "save();")
    assert done["saved"][0][1] == {}
    done = visit(path, load(text))
    assert done["seen"][1]["warning"].startswith("This file has a question twice, or a document twice for a question, ") and done["seen"][1]["progress"].startswith("0 of 2")
    (tmp_path / "qrels.json").write_text(text)
    said = subprocess.run([str(gate), "-qrels", str(tmp_path / "qrels.json"), "-baseline", str(tmp_path / "a.html-baseline.json"), "-candidate", str(tmp_path / "a.html-candidate.json")], check=False, capture_output=True, text=True)
    assert said.returncode == 1 and "duplicate object member name" in said.stderr


@pytest.mark.parametrize("grades, says", [((2, 1), True), ((2, 0), False), ((1, 1), False)], ids=["1 and 2", "with a 0", "1 alone"])
def test_a_file_without_a_0(tmp_path, gate, grades, says):
    """The gate has a hint for such qrels until the page adds its first 0, so the page says it."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    warning = visit(path, load({"q1": dict(zip(("q1-0", "x"), grades))}))["seen"][1]["warning"]
    assert warning == "Took 1 grades for this page from the file, and keeps 1 more for the file that you save." + (
        ABOVE_1 if max(grades) > 1 else "") + (
        " It has no grade of 0, so every document in it counts as relevant: right if it lists useful documents alone. If its lowest grade means useless, write 0 for it in the file and load it again." if says else "")


def test_a_loaded_file_stays_whole(tmp_path, gate):
    """A page of the first look and the qrels of an earlier candidate. What the page does not show, or shows and nobody
    judges anew, stays as it was, also a grade above 1 and where a question has a new document that is not judged, and
    after the page was opened again. Of two files the later one counts."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    before = {"q1": {"q1-0": 3, "q1-1": 0, "x": 1}, "q2": {"q2-0": 2, "y": 0}, "q9": {"z": 3}}
    done = visit(path, load(before) + "save();")
    assert done["saved"][0][1] == before
    assert done["seen"][1]["progress"] == "1 of 2 questions done. Question 1, document 2 of 2"
    said = visit(path, "press('0'); save();")
    assert said["saved"][0][1] == before | {"q2": {"q2-0": 2, "q2-1": 0, "y": 0}}
    # The grade of the file shows, and a press takes its place.
    look = visit(path, load({"q1": {"q1-0": 1, "x": 2}}) + "at = cards.findIndex(c => c.d.id === 'q2-0'); show(); look(); press('0'); save();")
    assert look["seen"][1]["document"] == "q2-0, judged 2 in a file"
    assert look["saved"][0][1] == {"q1": {"q1-0": 1, "q1-1": 0, "x": 2}, "q2": {"q2-0": 0, "q2-1": 0, "y": 0}, "q9": {"z": 3}}


def test_says_what_it_took(tmp_path, gate):
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    assert visit(path, load({"q1": {"q1-0": 3, "x": 1}, "q9": {"z": 0}}))["seen"][1]["warning"] == "Took 1 grades for this page from the file, and keeps 2 more for the file that you save." + ABOVE_1


def test_says_how_many_grades_it_replaced(tmp_path, gate):
    """One that was corrected on the page since an earlier file, and one of a document that the page does not show. The same grade again, and the first of a document, replace nothing."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"], questions=("q1",))
    act = load({"q1": {"q1-0": 1, "x": 1, "y": 0}}) + "look(); at = cards.findIndex(c => c.d.id === 'q1-0'); press('0');" + load({"q1": {"q1-0": 2, "q1-1": 0, "x": 0, "y": 0}})
    _, first, second = (s["warning"] for s in visit(path, act)["seen"])
    assert first == "Took 1 grades for this page from the file, and keeps 2 more for the file that you save."
    assert second == "Took 2 grades for this page from the file, and keeps 2 more for the file that you save. 2 of them took the place of another grade that the page had." + ABOVE_1


def test_goes_on_to_the_next_document_without_a_grade(tmp_path, gate):
    """A file has judged the second and the third document of five. A press on the first goes on to the fourth. Who goes back from there to change a grade gets the next document, whatever it has."""
    path = page(tmp_path, gate, "a.html", ["a", "b", "c", "d", "e"], questions=("q1",))
    act = "await load({ target: { files: [new Blob([JSON.stringify({ q1: { [cards[1].d.id]: 3, [cards[2].d.id]: 3 } })])] } }); seen.push(at); press('1'); seen.push(at); press('ArrowLeft'); press('ArrowLeft'); press('0'); seen.push(at, grades);"
    assert visit(path, act)["seen"][1:-1] == [0, 3, 2, [1, 0, 3, None, None]]


@pytest.mark.skipif(BROWSER != "chrome", reason="the drivers of the others tell the page of every file, as no person's choice does")
def test_the_same_file_again(tmp_path, gate):
    """The page says to mend the file and load it again, and then takes the mended file of the same name."""
    path, file = page(tmp_path, gate, "a.html", ["right", "wrong"]), tmp_path / "old.json"
    copy = path.with_suffix(".acted.html")
    copy.write_text(path.read_text(encoding="utf-8").replace("</body>", ACT % "for (const n of [1, 2]) { warn(''); document.title = `choose ${n}`; while (!$('warning').textContent) await new Promise(r => setTimeout(r, 10)); look(); }" + "</body>"), encoding="utf-8")
    tab = open_tab(copy.as_uri())
    for n, useless in ((1, 1), (2, 0)):
        until(lambda n=n: says(tab) == f"choose {n}")
        file.write_text(json.dumps({"q1": {"q1-0": 2, "q1-1": useless}}), encoding="utf-8")
        choose(tab, file)
    _, before, after, _ = saw(tab)["seen"]
    assert before["warning"].endswith("write 0 for it in the file and load it again.") and after["warning"].endswith(" 1 of them took the place of another grade that the page had." + ABOVE_1)


def test_its_own_file_with_a_grade_below_0(tmp_path, gate):
    """What the page of such qrels saves, the page of the next candidate takes."""
    grades = {"q1": {"q1-0": 2, "q1-1": -1}}
    [[_, saved]] = visit(page(tmp_path, gate, "a.html", ["right", "wrong"], qrels=grades), "press('1'); press('0'); save();")["saved"]
    done = visit(page(tmp_path, gate, "b.html", ["right", "wrong"]), load(saved) + "at = cards.findIndex(c => c.d.id === 'q1-1'); show(); look(); save();")
    assert saved["q1"] == grades["q1"] and len(saved["q2"]) == 2 and done["saved"][0][1] == saved
    assert done["seen"][2]["document"] == "q1-1, judged -1 in a file"


def test_a_file_that_is_no_qrels(tmp_path, gate):
    """The report, a run in each of its forms, the questions and a text: nothing of them comes in."""
    path = page(tmp_path, gate, "a.html", ["right", "wrong"])
    for content in ({"verdict": "pass", "to_judge": []}, {"q1": [{"id": "q1-0", "text": "right"}], "q2": []}, {"q1": {"q1-0": 0.9}}, {"q1": {"q1-0": 0, "q1-1": -1}}, {"q1": "how long"}, [], "q1 0 q1-0 1"):
        done = visit(path, load(content) + "look(); save();")
        assert done["seen"][1]["warning"] == "This file is not one that the page saved." and done["saved"][0][1] == {}, content
