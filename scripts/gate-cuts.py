"""How the gate sees that a run was cut at some number of documents a query, against another way to see it (D119).

Each DIR is a dataset's WORK of scripts/gate-unjudged.py, with qrels.txt and six runs of 100 documents a query.
The scores are cut to 8 steps, so that many are equal, and the serving run's top 10 is judged. For lists of
queries drawn from a dataset, and each ordered pair of runs, one beside itself too, the runs are changed so:

- few, uneven, strict: no run is cut. A search keeps the documents with 7 of the 8 steps or more, 10 to 40 of
  them, or those with 4 steps or more
- 55, 75, 85: that share of the queries finds 3 to 9 documents, the same number in both runs, and one run is cut at 10
- new: one run has 10 documents for about 60% of the queries, as saved before, and 100 for the new ones

GATE judges each. The way of the gate is "a fifth": the least number from -k up that a fifth of the queries have
exactly, while no more of them have more. The other is "a tenth": the greatest that a tenth have exactly. It is
tried by GATE on both runs with as many documents as it says. OUT gets a line for each kind and number of
queries: the cases, the errors by each way, and the silent wrong ones, where there is no error and the verdict is
neither that with 10 documents in both runs nor that with 100.

usage: python3 -I scripts/gate-cuts.py GATE OUT DIR...
"""

import collections
import concurrent.futures
import itertools
import os
import random
import re
import subprocess
import sys
import tempfile

STEPS, K = 8, 10


def read(directory):
    qrels, runs = collections.defaultdict(dict), {}
    with open(os.path.join(directory, "qrels.txt"), encoding="utf-8") as f:
        for q, _, d, grade in map(str.split, f):
            qrels[q][d] = grade
    for name in sorted(os.listdir(directory)):
        if name.endswith(".run"):
            run = runs[name[:-4]] = collections.defaultdict(list)
            with open(os.path.join(directory, name), encoding="utf-8") as f:
                for q, _, d, _, score, _ in map(str.split, f):
                    run[q].append((d, float(score)))
            for q, hits in run.items():
                run[q] = [(d, max(1, round(STEPS * s / hits[0][1]))) for d, s in hits]
    return qrels, runs


def change(run, queries, kind, found, rng):
    """The run of queries as the kind has it, where found has how many documents each query finds at most."""
    out = {}
    for q in queries:
        hits = run[q]
        if kind in ("few", "strict"):
            hits = [h for h in hits if h[1] >= {"few": 7, "strict": 4}[kind]]
        elif kind == "uneven":
            hits = hits[: rng.randint(10, 40)]
        out[q] = hits[: found[q]]
    return out


def first(run, n):
    return {q: hits[:n] for q, hits in run.items()}


def tenth(run):
    counts = collections.Counter(len(hits) for hits in run.values() if hits)
    return max((n for n, same in counts.items() if 10 * same >= counts.total()), default=0)


def judge(gate, tmp, qrels, base, cand):
    """The verdict on the runs as they are, and whether the gate stops at their depths."""
    paths = []
    for name, text in (("qrels", "".join(f"{q} 0 {d} {g}\n" for q, judged in qrels.items() for d, g in judged.items())),
                       *((name, "".join("".join(f"{q} Q0 {d} {i} {s} t\n" for i, (d, s) in enumerate(hits, 1)) or f"{q} Q0 none 1 0 none\n" for q, hits in run.items()))
                         for name, run in (("base", base), ("cand", cand)))):
        paths.append(os.path.join(tmp, name))
        with open(paths[-1], "w", encoding="utf-8") as f:
            f.write(text)
    done = subprocess.run([gate, "-qrels", paths[0], "-baseline", paths[1], "-candidate", paths[2], "-out", os.path.join(tmp, "report")], check=False, capture_output=True, text=True)
    if done.returncode != 1:
        return {0: "pass", 2: "fail", 3: "cannot tell"}[done.returncode], False
    return re.search(r'the verdict turns on that: "([a-z ]+)" as they are', done.stderr)[1], True


def case(gate, sets, kind, n, name, x, y, cut, seed):
    qrels, runs = sets[name]
    rng = random.Random(f"{kind} {n} {name} {x} {y} {cut} {seed}")
    queries = rng.sample(sorted(q for q in qrels if runs[x][q]), n)
    judged = {q: {d: qrels[q].get(d, 0) for d, _ in runs[x][q][:10]} for q in queries}
    found = {q: 100 for q in queries}
    if kind.isdigit():
        found = {q: rng.randint(3, 9) if 100 * rng.random() < int(kind) else 100 for q in queries}
    old = {q: 10 if rng.random() < 0.6 else 100 for q in queries}
    pair = []
    for side, run in enumerate((runs[x], runs[y])):
        changed = side == cut or cut == 2
        run = change(run, queries, kind if changed else "", found, rng)
        if changed and kind == "new":
            run = {q: hits[: old[q]] for q, hits in run.items()}
        pair.append(first(run, 10) if changed and kind.isdigit() else run)
    with tempfile.TemporaryDirectory() as tmp:
        verdict, fifth = judge(gate, tmp, judged, *pair)
        cuts = [c for c in map(tenth, pair) if c >= K]
        at = min(cuts, default=0)
        other = 0 < at < max(len(hits) for run in pair for hits in run.values()) and judge(gate, tmp, judged, *(first(run, at) for run in pair))[0] != verdict
        silent = False
        if kind.isdigit() or kind == "new":
            whole = [change(run, queries, "", found, rng) for run in (runs[x], runs[y])]
            silent = verdict not in {judge(gate, tmp, judged, *(first(run, d) for run in whole))[0] for d in (10, 100)}
    return kind, n, fifth, other, silent and not fifth, silent and not other


def main(gate, out, *dirs):
    sets = {os.path.basename(d.rstrip("/")): read(d) for d in dirs}
    jobs = [(gate, sets, kind, n, name, x, y, cut, seed)
            for kind, sizes, cuts, seeds in [(k, (30, 60, 100), (0, 1, 2), 2) for k in ("few", "uneven", "strict")] + [(k, (30, 100), (0, 1), 1) for k in ("55", "75", "85", "new")]
            for n in sizes for name in sets for x, y in itertools.product(sets[name][1], repeat=2) for cut in cuts for seed in range(seeds)]
    counts = collections.defaultdict(lambda: [0] * 5)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        for kind, n, *found in pool.map(lambda job: case(*job), jobs):
            counts[kind, n] = [a + b for a, b in zip(counts[kind, n], [1, *found])]
    with open(out, "w", encoding="utf-8") as f:
        print("kind", "queries", "cases", "errors_fifth", "errors_tenth", "silent_fifth", "silent_tenth", sep="\t", file=f)
        for key, row in counts.items():
            print(*key, *row, sep="\t", file=f)


if __name__ == "__main__":
    main(*sys.argv[1:])
