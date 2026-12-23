"""The queries that cmd/gate's TestGroupRates draws, with their classes and BM25 scores (D085).

For each query of the seven datasets of results/rerank/perquery, the classes it belongs to by its
text: question (a question mark at the end, or an interrogative or auxiliary verb at the start),
digit, short (at most the dataset's lower quartile of words) and long (at least the upper one); and
the classes of the trial of gate-v0.2.0 on SciFact (negation, parentheses, abbreviation, digit) and on
NFCorpus (digit, question-mark, one-word). For the six datasets with a BM25 flat run in
results/bm25-flat.sha256, nDCG@10 of that run, of that run with its scores rounded to one decimal, and
of the run that gives each query the results of another query, by a permutation of the seed 85.

DATA holds the BEIR datasets as scripts/data.sh unpacks them, RUNS the runs of `make bm25`, and
bin/eval scores them. Writes results/gate-groups/queries.tsv (or OUT). Standard library only.

usage: python3 -I scripts/gate-groups.py DATA RUNS [OUT]
"""

import collections
import json
import os
import random
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BM25 = ("scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid")
ASKS = re.compile(
    r"(what|who|whom|whose|which|when|where|why|how|is|are|was|were|do|does|did|can|could|should|would|will|has|have|had)\b", re.I)
TRIAL = {
    "scifact": {"negation": r"\b(not|no|without)\b", "parentheses": r"[()]", "abbreviation": r"\b[A-Z]{3,}\b", "digit": r"\d"},
    "nfcorpus": {"digit": r"\d", "question-mark": r"\?", "one-word": r"^\S+$"},
}


def classes(texts):
    """The natural classes of each query of texts, {query ID: text}."""
    words = {q: len(t.split()) for q, t in texts.items()}
    order = sorted(words.values())
    lower, upper = order[len(order) // 4], order[3 * len(order) // 4]
    return {q: [c for c, has in (("question", t.rstrip().endswith("?") or ASKS.match(t.lstrip())), ("digit", re.search(r"\d", t)),
                                 ("short", words[q] <= lower), ("long", words[q] >= upper)) if has] for q, t in texts.items()}


def ndcg(data, run):
    """{query ID: nDCG@10} of run, {query ID: [(document ID, score)]}, as bin/eval prints it."""
    with tempfile.NamedTemporaryFile("w", suffix=".run", encoding="utf-8") as f:
        f.writelines(f"{q} Q0 {d} 0 {s} t\n" for q, hits in run.items() for d, s in hits)
        f.flush()
        out = subprocess.run([os.path.join(REPO, "bin", "eval"), "-data", data, "-run", f.name, "-per-query"], check=True, capture_output=True, text=True).stdout
    return {line.split("\t")[0]: line.split("\t")[1] for line in out.splitlines()[1:]}


def rows(dataset, data, runs):
    with open(os.path.join(data, "qrels", "test.tsv"), encoding="utf-8") as f:
        judged = sorted({line.split("\t")[0] for line in f.readlines()[1:]})
    with open(os.path.join(data, "queries.jsonl"), encoding="utf-8") as f:
        all_texts = {r["_id"]: r["text"] for r in map(json.loads, f)}
    texts = {q: all_texts[q] for q in judged}
    natural, scores = classes(texts), [collections.defaultdict(lambda: "-")] * 3
    if dataset in BM25:
        run = collections.defaultdict(list)
        with open(os.path.join(runs, f"{dataset}.run"), encoding="utf-8") as f:
            for line in f:
                q, _, d, _, s, _ = line.split()
                run[q].append((d, float(s)))
        shuffled = judged[:]
        random.Random(85).shuffle(shuffled)
        # The query after each in the shuffled order, so that none keeps its own results.
        other = {q: run[shuffled[i - 1]] for i, q in enumerate(shuffled)}
        scores = [ndcg(data, r) for r in (run, {q: [(d, round(s, 1)) for d, s in hits] for q, hits in run.items()}, other)]
    for q in judged:
        trial = [c for c, p in TRIAL.get(dataset, {}).items() if re.search(p, texts[q])]
        yield (dataset, q, ",".join(natural[q]) or "-", ",".join(trial) or "-", *(s[q] for s in scores))


def main(argv):
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__.rsplit("usage: ", 1)[1])
    out = argv[2] if len(argv) == 3 else os.path.join(REPO, "results", "gate-groups", "queries.tsv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        print("dataset", "qid", "natural", "trial", "flat", "rounded", "other", sep="\t", file=f)
        for dataset in (*BM25, "nq"):
            for r in rows(dataset, os.path.join(argv[0], dataset), argv[1]):
                print(*r, sep="\t", file=f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
