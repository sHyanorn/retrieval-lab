"""What the errors of a judge that is no person do to the gate's verdict, on WANDS (D127).

runs: the six systems of gate-products.py on the copy of WANDS at https://huggingface.co/datasets/napsternxg/wands,
commit 16cff4fbe4b46ee0b382e7901ee62461f88a2cb1, whose DATA holds train.parquet, dev.parquet and test.parquet. MODEL
is that of gate-products.py. All are checked against their SHA-256. WORK gets what the next steps read.

answers: a model at GGUF answers for the documents in the top 10 of any of the six systems, for the queries in the
order of their hashes, until HOURS are over. It writes model-answers.tsv of OUT and goes on with one that is there.

count: draws queries, lets judges grade the pool of each pair of systems, applies the gate's rules and writes
pools.tsv, rates.tsv, audit.tsv, sides.tsv, list.tsv (D141) and, with model-answers.tsv, model.tsv and model-audit.tsv of OUT. With GATE, a binary of
the gate, it compares 120 of its verdicts with those of the gate and stops if one differs.

usage: uv run --no-project --python 3.12 --with bm25s==0.3.17,PyStemmer==3.2.1,onnxruntime==1.32.0,tokenizers==0.23.3,numpy==2.5.5,pandas==3.1.2,pyarrow==27.0.0,scipy==1.17.0 \\
    python -I scripts/gate-judges.py runs DATA MODEL WORK
  (the same with llama-cpp-python) python -I scripts/gate-judges.py answers WORK GGUF HOURS OUT
  (the same) python -I scripts/gate-judges.py count WORK OUT [GATE]
"""

import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEMS = ["title", "titleclass", "alltext", "dense", "hybrid", "hybrid-all"]
SHA256 = {
    "train": "048c708d9ab23026cb6c6e1e69f085c25210d1b015b39e5dfe1069ac744c3c01",
    "dev": "4c626d94c2279d13d642b8fe4e33b01439c5a282a495cff5c03d70d90d2478b4",
    "test": "2d99bb6d5efc495c42e75c790ba43c6b97cc56b665f73d5b26207ec398b79a12",
}
RIGHT, WRONG = 0.80, 0.05  # the shares of the right and of the wrong documents that a made-up judge calls right
LEANS = ["words", "length", "new", "old"]
STRENGTHS = {"weak": 1.0, "strong": 2.0, "slight": 0.25, "mild": 0.5}  # by how much the log odds of "right" rise with one standard deviation
DRAWS, SETS = 1000, 40  # draws for each pair, and how many times a judge's errors are drawn anew for them
PERSON = [10, 20, 30, 50]  # queries that a person judges too
PROMPT = (
    "You judge the results of a furniture shop's search. Say 1 if the product fully matches what the shopper searched for, "
    "and 0 if it matches in part or not at all. Answer with the digit alone."
)


def runs(data, model, work):
    import pandas as pd

    products = runpy.run_path(os.path.join(HERE, "gate-products.py"), run_name="products")

    def wands(_):
        parts = []
        for name, want in SHA256.items():
            path = os.path.join(data, name + ".parquet")
            with open(path, "rb") as f:
                got = hashlib.file_digest(f, "sha256").hexdigest()
            if got != want:
                sys.exit(f"{path}: SHA-256 {got}, want {want}")
            parts.append(pd.read_parquet(path))
        rows = pd.concat(parts).sort_values("id")
        names = ["product_name", "product_class", "category hierarchy", "product_features", "product_description"]
        rows[names] = rows[names].fillna("")
        for name in ("query_id", "product_id"):
            rows[name + "_text"] = rows[name].astype(str)
        p = rows.drop_duplicates("product_id").sort_values("product_id").reset_index(drop=True)
        q = rows.drop_duplicates("query_id").sort_values("query_id")
        texts = {"title": p.product_name, "titleclass": p.product_name + " " + p.product_class}
        texts["alltext"] = texts["titleclass"] + " " + p["category hierarchy"] + " " + p.product_features + " " + p.product_description
        with open(os.path.join(work, "products.json"), "w", encoding="utf-8") as f:
            shown = "Product: " + p.product_name + "\nClass: " + p.product_class + "\nDescription: " + p.product_description
            json.dump(dict(zip(p.product_id_text, shown)), f)
        return p.product_id_text, texts, dict(zip(q.query_id_text, q["query"])), zip(rows.query_id_text, rows.product_id_text, rows.label)

    os.makedirs(work, exist_ok=True)
    products["main"].__globals__["wands"] = wands
    products["main"]("wands", data, model, work, os.path.join(work, "wands-queries.tsv"))


def read(work):
    """The queries in the order of their hashes, the first 10 documents of each system, the grades and the documents' texts."""
    with open(os.path.join(work, "queries.json"), encoding="utf-8") as f:
        queries = json.load(f)
    with open(os.path.join(work, "products.json"), encoding="utf-8") as f:
        texts = json.load(f)
    qids = sorted(queries, key=lambda q: hashlib.sha256(q.encode()).hexdigest())
    top = {}
    for s in SYSTEMS:
        hits = {}
        with open(os.path.join(work, s + ".run")) as f:
            for line in f:
                q, _, d, _, score, _ = line.split()
                hits.setdefault(q, []).append((float(score), d))
        top[s] = {q: [d for _, d in sorted(hits.get(q, []), reverse=True)[:10]] for q in qids}  # trec_eval's order
    grades = {}
    with open(os.path.join(work, "qrels.txt")) as f:
        for line in f:
            q, _, d, g = line.split()
            grades[q, d] = int(g)
    return qids, queries, top, grades, texts


def answers(work, gguf, hours, out):
    from llama_cpp import Llama

    until = time.time() + 3600 * float(hours)
    qids, queries, top, _, texts = read(work)
    path, done = os.path.join(out, "model-answers.tsv"), set()
    if os.path.exists(path):
        with open(path) as f:
            done = {line.split("\t")[0] for line in f}
    llm = Llama(gguf, n_ctx=2048, n_batch=512, n_threads=4, n_threads_batch=4, verbose=False)
    for q in qids:
        if time.time() > until:
            break
        if q in done:
            continue
        lines = []
        for d in sorted({d for s in SYSTEMS for d in top[s][q]}):
            prompt = (f"<|im_start|>system\n{PROMPT}<|im_end|>\n<|im_start|>user\nSearch: {queries[q]}\n{texts[d][:1000]}<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n")
            said = llm(prompt, max_tokens=1, temperature=0)["choices"][0]["text"]
            lines.append(f"{q}\t{d}\t{said if said in ('0', '1') else '-'}\n")
        with open(path, "a") as f:  # a query is whole or not there
            f.write("".join(lines))


class Pools:
    """The documents of the top k of the six systems, as one list, and for each pair of systems their places in it."""

    def __init__(self, qids, top, k):
        self.index, self.k = {}, k
        for q in qids:
            for s in SYSTEMS:
                for d in top[s][q][:k]:
                    self.index.setdefault((q, d), len(self.index))
        self.top = {s: np.full((len(qids), k), -1) for s in SYSTEMS}
        for s in SYSTEMS:
            for i, q in enumerate(qids):
                for j, d in enumerate(top[s][q][:k]):
                    self.top[s][i, j] = self.index[q, d]
        self.query = np.zeros(len(self.index), int)
        number = {q: i for i, q in enumerate(qids)}
        for (q, _), i in self.index.items():
            self.query[i] = number[q]

    def of(self, a, b):
        """Whether each document is in the top k of a, and of b."""
        out = []
        for s in (a, b):
            held = np.zeros(len(self.index) + 1, bool)
            held[self.top[s].ravel()] = True
            out.append(held[:-1])
        return out

    def scores(self, says, a, b):
        """nDCG@k of a and b for each query, where says has the grade, 1 or 0, of each document of their pool."""
        says = np.append(says, 0).astype(float)  # the last for a place without a document
        discount = 1 / np.log2(np.arange(2, self.k + 2))
        in_a, in_b = self.of(a, b)
        right = np.bincount(self.query, (in_a | in_b) * says[:-1], self.top[a].shape[0]).astype(int)
        ideal = np.append(0, np.cumsum(discount))[np.minimum(right, self.k)]
        return [np.divide(says[self.top[s]] @ discount, ideal, out=np.zeros(len(ideal)), where=ideal > 0) for s in (a, b)]


def verdicts(base, cand, largest=0.5, share=0.05):
    """The gate's verdict on each row of queries: 0 pass, 2 fail, 3 cannot tell."""
    from scipy import stats

    n, change = base.shape[1], cand - base
    b, c = np.round(base, 4), np.round(cand, 4)
    worse, better = ((b - c) > largest - 1e-9).sum(1), ((c - b) > largest - 1e-9).sum(1)
    sign = np.where(worse > 0, stats.binom.sf(worse - 1, worse + better, 0.5), 1)
    mean, half = change.mean(1), stats.t.ppf(0.975, n - 1) * change.std(1, ddof=1) / math.sqrt(n)
    failed = (sign <= 0.025) | (mean + half < -1e-9)
    passed = np.round(np.maximum(mean - half, -1), 4) >= -np.round(share * base.mean(1), 4) - 1e-9
    passed &= (base.mean(1) > 0) | (cand.mean(1) > 0)  # two means of 0 compare nothing (D137)
    return np.where(failed, 2, np.where(passed, 0, 3))


def leaning(lean, strength, right, z):
    """The chance that a judge calls each document right. Over all documents it finds RIGHT of the right ones and WRONG of the wrong ones."""
    if lean == "person":
        return right.astype(float)
    out = np.zeros(len(right))
    for which, share in ((right, RIGHT), (~right, WRONG)):
        low, high = -60.0, 60.0
        for _ in range(60):
            mid = (low + high) / 2
            p = 1 / (1 + np.exp(-(mid + strength * z[which])))
            low, high = (mid, high) if p.mean() < share else (low, mid)
        out[which] = p
    return out


def listed(pools, right, chance, a, b, rng):
    """The verdicts where a person judged b's documents alone and the gate lists those of a that are left (D136), once a judge has judged these.

    For each number of queries, the share of the draws with such a list, and of all draws those that it then passes, cannot tell and fails (D141).
    """
    _, in_b = pools.of(a, b)
    first, held = pools.scores(right & in_b, a, b), pools.top[a] >= 0
    unjudged = 1 - np.append(in_b, False)[pools.top[a]].sum(1) / np.maximum(held.sum(1), 1)
    asked = np.flatnonzero((pools.top[b] >= 0).any(1))  # a query for which b finds nothing has no judgement
    got = {n: [] for n in (50, 100, 200)}
    for _ in range(SETS):
        then = pools.scores(np.where(in_b, right, rng.random(len(right)) < chance), a, b)
        for n in got:
            draw = rng.choice(asked, size=(DRAWS // SETS, n))
            comes = (verdicts(first[0][draw], first[1][draw]) == 0) & (np.round(unjudged[draw].mean(1), 4) > 0.2)
            got[n].append(np.where(comes, verdicts(then[0][draw], then[1][draw]), -1))
    return {n: [f"{np.mean(v):.4f}" for v in [x >= 0, *(x == v for v in (0, 3, 2))]] for n, x in ((n, np.concatenate(v)) for n, v in got.items())}


def standard(x):
    return (x - x.mean()) / x.std()


def classes(change, base):
    share = change / base
    return "a loss above 5%" if share < -0.05 else "a loss up to 5%" if share < 0 else "a gain up to 5%" if share <= 0.05 else "a gain above 5%"


def lean_of(extra, query, queries):
    """For each query, by how many documents more extra, what a judge calls right beyond a person, falls on the candidate's side."""
    return np.bincount(query, extra, queries)


def refused(x):
    """Whether the mean of each row of x lies above 0 by more than 1.3 standard errors, about one chance in ten without a lean."""
    return x.mean(1) > 1.3 * x.std(1, ddof=1) / math.sqrt(x.shape[1])


def table(path, rows):
    with open(path, "w") as f:
        for row in rows:
            print(*row, sep="\t", file=f)
    print(path, len(rows) - 1, "rows", flush=True)


def check(gate, pools, says, pairs, rng):
    """Compares verdicts with the gate's own, on draws without replacement, whose queries have IDs of their own."""
    for n in range(120):
        a, b = pairs[n % len(pairs)]
        size = (30, 60, 100)[n % 3]
        draw = rng.choice(len(pools.top[a]), size, replace=False)
        base, cand = pools.scores(says, a, b)
        want = int(verdicts(base[draw][None], cand[draw][None])[0])
        with tempfile.TemporaryDirectory() as tmp:
            held = pools.of(a, b)
            qrels = [f"q{pools.query[i]} 0 d{i} {int(says[i])}" for i in np.flatnonzero(held[0] | held[1]) if pools.query[i] in draw]
            files = {"qrels": "\n".join(qrels)}
            for name, s in (("baseline", a), ("candidate", b)):
                files[name] = "\n".join(f"q{q} Q0 d{d} {j} {-j} t" if d >= 0 else f"q{q} Q0 none 1 0 none" for q in draw for j, d in enumerate(pools.top[s][q]) if d >= 0 or j == 0)
            args = [gate, "-out", os.path.join(tmp, "report.json"), "-k", str(pools.k)]
            for name, text in files.items():
                with open(os.path.join(tmp, name), "w") as f:
                    f.write(text + "\n")
                args += ["-" + name, os.path.join(tmp, name)]
            done = subprocess.run(args, check=False, capture_output=True, text=True)
        if done.returncode != want:
            sys.exit(f"{a} to {b}, {size} queries: the gate ends with {done.returncode}, the count with {want}\n{done.stderr}")
    print("120 verdicts are the gate's", flush=True)


def shares(said):
    return [f"{np.mean(said == v):.4f}" for v in (0, 3, 2)]


TRUE = {}  # by pair, the mean of the serving run and the change in nDCG@10, by the grades of a person


def count(work, out, gate=None):
    import Stemmer

    qids, queries, top, grades, texts = read(work)
    pairs = [(a, b) for a in SYSTEMS for b in SYSTEMS if a != b]
    stem = Stemmer.Stemmer("english")

    def words(text):
        return set(stem.stemWords("".join(c if c.isalnum() else " " for c in text.lower()).split()))

    rows = [("k", "serving", "candidate", "documents a query", "10% of the queries have at most", "90% have at most")]
    rates = [("judge", "k", "serving", "candidate", "serving's mean", "true change", "class", "queries", "pass", "cannot tell", "fail")]
    audit = [("judge", "serving", "candidate", "class", "queries of a person", "refused")]
    found = [("judge", "serving", "candidate", "right, candidate's alone", "right, serving run's alone", "wrong, candidate's alone", "wrong, serving run's alone")]
    lists = [("judge", "serving", "candidate", "true change", "class", "queries", "list", "pass", "cannot tell", "fail")]
    for k in (10, 5):
        pools = Pools(qids, top, k)
        keys = list(pools.index)
        right = np.array([grades.get(key, 0) == 2 for key in keys])
        asked = {q: words(text) for q, text in queries.items()}
        held = {d: words(text) for d, text in {d: texts[d] for _, d in keys}.items()}
        z = {"words": standard(np.array([len(asked[q] & held[d]) / max(len(asked[q]), 1) for q, d in keys])),
             "length": standard(np.log([len(texts[d]) for _, d in keys]))}
        if gate:
            check(gate, pools, right, pairs, np.random.default_rng(1))
        judges = [("person", "")]
        if k == 10:
            judges += [("random", "")] + [(lean, strength) for lean in LEANS for strength in ("weak", "strong")]
            judges += [("new", strength) for strength in ("slight", "mild")]  # added after the others were read
        for a, b in pairs:
            in_a, in_b = pools.of(a, b)
            number = np.bincount(pools.query[in_a | in_b], minlength=len(qids))
            rows.append((k, a, b, f"{number.mean():.2f}", *(int(np.quantile(number, x)) for x in (0.1, 0.9))))
            truth = pools.scores(right, a, b)
            # The class is that of the change in nDCG@10 by a person's grades, for both depths.
            if k == 10:
                TRUE[a, b] = truth[0].mean(), truth[1].mean() - truth[0].mean()
            base, change = TRUE[a, b]
            side = in_b.astype(float) - in_a  # 1 for a document of the candidate alone, -1 for one of the serving run alone
            pool = in_a | in_b
            for lean, strength in judges:
                rng = np.random.default_rng(list(f"{lean} {strength} {a} {b} {k}".encode()))  # the same draws whatever else is counted
                x = {"new": side, "old": -side}.get(lean, z.get(lean, side))
                chance = np.zeros(len(right))
                chance[pool] = leaning(lean, STRENGTHS.get(strength, 0), right[pool], standard(x[pool]))
                said, stops = {n: [] for n in (50, 100, 200)}, {m: [] for m in PERSON}
                for _ in range(1 if lean == "person" else SETS):
                    says = rng.random(len(right)) < chance
                    scores = pools.scores(says, a, b)
                    extra = lean_of((says.astype(float) - right) * side, pools.query, len(qids))
                    for n in said:
                        draw = rng.integers(len(qids), size=(DRAWS if lean == "person" else DRAWS // SETS, n))
                        said[n].append(verdicts(scores[0][draw], scores[1][draw]))
                        if n == 100:
                            for m in PERSON:
                                stops[m].append(refused(extra[draw[:, :m]]))
                name = f"{lean} {strength}".strip()
                for n, v in said.items():
                    rates.append((name, k, a, b, f"{base:.4f}", f"{change:+.4f}", classes(change, base), n, *shares(np.concatenate(v))))
                if k == 10:
                    rng = np.random.default_rng(list(f"{lean} {strength} {a} {b} list".encode()))
                    lists += [(name, a, b, f"{change:+.4f}", classes(change, base), n, *v) for n, v in listed(pools, right, chance, a, b, rng).items()]
                if lean in ("new", "random"):
                    sides = [chance[pool & (side == x) & right].mean() for x in (1, -1)] + [chance[pool & (side == x) & ~right].mean() for x in (1, -1)]
                    found.append((name, a, b, *(f"{x:.4f}" for x in sides)))
                if lean != "person":
                    audit += [(name, a, b, classes(change, base), m, f"{np.concatenate(v).mean():.4f}") for m, v in stops.items()]
    table(os.path.join(out, "pools.tsv"), rows)
    table(os.path.join(out, "rates.tsv"), rates)
    table(os.path.join(out, "audit.tsv"), audit)
    table(os.path.join(out, "sides.tsv"), found)
    table(os.path.join(out, "list.tsv"), lists)
    path = os.path.join(out, "model-answers.tsv")
    if os.path.exists(path):
        model(path, out, qids, top, grades, pairs)


def model(path, out, qids, top, grades, pairs):
    """The same with a model's answers, on draws of the queries that it answered, whose grades by a person give the truth."""
    said = {}
    with open(path) as f:
        for line in f:
            q, d, answer = line.rstrip("\n").split("\t")
            said[q, d] = answer
    answered = {q for q, _ in said}
    qids = [q for q in qids if q in answered]
    pools = Pools(qids, top, 10)
    keys = list(pools.index)
    right, says = np.array([grades.get(key, 0) == 2 for key in keys]), np.array([said[key] == "1" for key in keys])
    agreed, chance = (right == says).mean(), right.mean() * says.mean() + (1 - right.mean()) * (1 - says.mean())
    rows = [("queries", len(qids)), ("documents", len(keys)), ("neither 0 nor 1", sum(said[key] == "-" for key in keys)),
            ("right ones found", f"{says[right].mean():.4f}"), ("wrong ones called right", f"{says[~right].mean():.4f}"), ("kappa", f"{(agreed - chance) / (1 - chance):.4f}"),
            ("judge", "serving", "candidate", "serving's mean", "true change", "class", "queries", "pass", "cannot tell", "fail")]
    audit = [("serving", "candidate", "class", "queries of a person", "refused")]
    for a, b in pairs:
        in_a, in_b = pools.of(a, b)
        truth, by_model = pools.scores(right, a, b), pools.scores(says, a, b)
        base, change = truth[0].mean(), truth[1].mean() - truth[0].mean()
        extra = lean_of((says.astype(float) - right) * (in_b.astype(float) - in_a), pools.query, len(qids))
        rng = np.random.default_rng(list(f"model {a} {b}".encode()))
        for n in (50, 100):
            draw = rng.integers(len(qids), size=(DRAWS, n))
            for name, scores in (("person", truth), ("model", by_model)):
                rows.append((name, a, b, f"{base:.4f}", f"{change:+.4f}", classes(change, base), n, *shares(verdicts(scores[0][draw], scores[1][draw]))))
        audit += [(a, b, classes(change, base), m, f"{refused(extra[draw[:, :m]]).mean():.4f}") for m in PERSON]
    table(os.path.join(out, "model.tsv"), rows)
    table(os.path.join(out, "model-audit.tsv"), audit)


if __name__ == "__main__":
    {"runs": runs, "answers": answers, "count": count}[sys.argv[1]](*sys.argv[2:])
