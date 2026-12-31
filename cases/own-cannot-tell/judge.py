import json
import re
import subprocess
import sys

PROMPT = {"serving": 5, "candidate": 5}  # the most passages that go into the prompt
LETTER = r"[^\W\u0e00-\U0010ffff]"  # or a digit, of a script with spaces between its words


def plain(text):
    return re.sub(r"[*_`]", "", text.casefold())


def pattern(quote):
    """The quote with any space between its parts, and none of its words or numbers within a longer one."""
    parts = re.findall(rf"{LETTER}+(?:[.,]\d+)*|\S", plain(quote))
    whole = rf"(?<!{LETTER})(?<!\d[.,])%s(?!{LETTER}|[.,]\d)"
    return r"\s*".join(whole % re.escape(p) if re.match(LETTER, p) else re.escape(p) for p in parts)


def write(name, content):
    with open(name, "w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False)


with open("questions.json", encoding="utf-8") as f:
    questions = json.load(f)
for q, question in questions.items():
    quotes = question["quotes"]
    if not isinstance(quotes, list) or not quotes or not all(isinstance(x, str) and re.search(r"[^\W_]", x) for x in quotes):
        sys.exit(f'{q}: "quotes" has to be a list of texts, each with a letter or a digit, such as ["within 30 days"]')
qrels = {q: {"answer": 1} for q in questions}
for name, n in PROMPT.items():
    with open(name + ".json", encoding="utf-8") as f:
        found = json.load(f)
    if lacks := [q for q in questions if q not in found]:
        sys.exit(f"{name}.json lacks {len(lacks)} of the questions: {', '.join(lacks[:5])}; run the search on them, and write [] only where it ran and found nothing")
    if (most := max(len(found[q]) for q in questions)) != n:
        sys.exit(f"{name}.json has up to {most} passages for a question, and PROMPT says {n}: save the passages that go into the prompt and no others, and write their number into PROMPT")
    run = {}
    for q, question in questions.items():
        passages = found[q]
        ids = [p["id"] for p in passages] + [f"empty-{i + 1}" for i in range(n, max(PROMPT.values())) if passages]
        if len({*ids, "answer"}) <= len(ids):
            sys.exit(f'{name}.json, {q}: every passage needs an ID of its own, other than "answer", such as its document\'s with a number')
        right = [p["id"] for p in passages if any(re.search(pattern(quote), plain(p["text"])) for quote in question["quotes"])]
        answer = min(right, key=str, default=None)  # the same one in any order of the passages
        run[q] = {"answer" if x == answer else x: -i for i, x in enumerate(ids)}
        qrels[q] = dict.fromkeys(run[q], 0) | qrels[q]  # every other passage was looked at too
    if not any("answer" in names for names in run.values()):
        sys.exit(f"{name}.json: no passage holds a quote of its question, so the quotes or the passages are of another text, the passages stand under other questions, or the search finds nothing right")
    write(name + "-run.json", run)
    size, short = sum(len(p["text"]) for q in questions for p in found[q]) // len(questions), sum(len(found[q]) < n for q in questions)
    print(f"{name}: {size} characters of passages a question; {short} questions with fewer than {n} passages; questions without a quote in the prompt:", ", ".join(q for q in run if "answer" not in run[q]) or "none", file=sys.stderr)
write("qrels.json", qrels)
files = ["-qrels", "qrels.json", "-baseline", "serving-run.json", "-candidate", "candidate-run.json"]
try:
    sys.exit(subprocess.run(["gate", *files, *sys.argv[1:], "-metric", f"recall@{max(PROMPT.values())}"]).returncode)
except FileNotFoundError:
    sys.exit("gate is not on the PATH: https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#install says how to install it; go install puts it into the folder bin of go env GOPATH")
