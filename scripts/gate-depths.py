"""How often two depths change the gate's verdict without a word (D119).

RUNS holds a directory for each dataset, as scripts/gate-unjudged.py and scripts/gate-products.py write them, with qrels.txt
and six runs of 100 documents a query. GATE is a built command. The scores of each run are rounded to 8 or to 20 steps of the
query's highest score, which gives equal scores as a coarse ranking has them, and the documents stay in the run's order. Each
ordered pair of the six systems, and each system against itself, is gated with other numbers of documents saved in the two runs.
Under "few" 55% of the queries, drawn at random, find only 3 to 9 documents. OUT gets a line for each pair, with the verdict
for each two depths, serving run first: p, f, c, E for the error on depths, x for another error, as where a run lacks a query.

usage: python3 -I scripts/gate-depths.py GATE RUNS OUT [DATASET...]
"""

import multiprocessing
import os
import random
import subprocess
import sys
import tempfile

EQUAL, NEAR, FAR = ["100/100", "10/10"], ["15/10", "19/10", "10/15", "10/19"], ["100/10", "10/100"]


def load(path, steps):
    run = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            q, _, d, _, score, _ = line.split()
            run.setdefault(q, []).append((d, float(score)))
    for q, hits in run.items():
        top = hits[0][1] or 1
        run[q] = sorted(((d, round(v / top * steps) / steps) for d, v in hits), key=lambda h: -h[1])
    return run


def verdict(gate, qrels, base, cand, depths, few):
    for name, run, n in zip("bc", (base, cand), map(int, depths.split("/"))):
        with open(name, "w", encoding="utf-8") as f:
            for q, hits in run.items():
                for i, (d, v) in enumerate(hits[: min(n, few.get(q, n))], 1):
                    f.write(f"{q} Q0 {d} {i} {v!r} r\n")
    p = subprocess.run([gate, "-qrels", qrels, "-baseline", "b", "-candidate", "c", "-out", "r.json"], capture_output=True, text=True)
    if p.returncode == 1:
        last = p.stderr.strip().splitlines()[-1]
        return "E" if "typical query" in last or "is cut at" in last else "x"
    return {0: "p", 2: "f", 3: "c"}[p.returncode]


def job(args):
    gate, runs, data, serving, steps = args
    folder = os.path.join(runs, data)
    systems = sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".run"))
    run = {s: load(os.path.join(folder, s + ".run"), steps) for s in systems}
    qrels, rnd, qids = os.path.join(folder, "qrels.txt"), random.Random(data + serving), sorted(run[serving])
    few = {q: rnd.randint(3, 9) for q in rnd.sample(qids, int(0.55 * len(qids)))}
    lines = []
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        for s in systems:
            v = {d: verdict(gate, qrels, run[serving], run[s], d, {}) for d in EQUAL + NEAR + FAR}
            v |= {"few/" + d: verdict(gate, qrels, run[serving], run[s], d, few) for d in EQUAL + FAR}
            lines.append([data, serving, s, steps, *v.values()])
        os.chdir("/")
    return lines


def main(gate, runs, out, *sets):
    gate, runs, out = map(os.path.abspath, (gate, runs, out))
    jobs = [(gate, runs, d, f[:-4], steps) for d in sets or sorted(os.listdir(runs)) for f in sorted(os.listdir(os.path.join(runs, d))) if f.endswith(".run") for steps in (8, 20)]
    with multiprocessing.Pool(4) as pool, open(out, "w", encoding="utf-8") as f:
        print("dataset", "serving", "candidate", "steps", *EQUAL, *NEAR, *FAR, *("few/" + d for d in EQUAL + FAR), sep="\t", file=f)
        for lines in pool.imap(job, jobs):
            for line in lines:
                print(*line, sep="\t", file=f)


if __name__ == "__main__":
    main(*sys.argv[1:])
