"""What becomes of a candidate when a team does what the gate's last line says (D116), by asking built commands.

A team starts with 50 or 100 queries and the serving run's top 10 judged, a document that the qrels do not list with the grade
0. It judges the first 300 of to_judge and gates again, or adds as many queries as the line names, up to 1,000 in all, and
judges both top 10s for them. It stops at pass, at fail, and where nothing is left to judge and more queries would probably not
pass the candidate. The same draws go to GATE050, a build of gate-v0.5.0, to GATE, and to GATE with both top 10s judged from
the start. Queries are drawn with replacement from those for which the serving run finds something, and one drawn twice counts
as two. The truth is the change in nDCG@10 over all queries by the full qrels.

RUNS holds a directory for each dataset, as scripts/gate-unjudged.py and scripts/gate-products.py write them. OUT gets a line
for each ordered pair and number of queries: the candidate's change, the draws, and how many of them pass and fail: with
gate-v0.5.0 at the first look and at the end, with both top 10s judged at the first look and at the end, and with GATE before
a query is added and at the end; then the draws in which GATE and both top 10s judged differ on a pass, before a query is added
or at the end. Each pair has 100 draws, 200 on SciFact, NFCorpus and WANDS, and 1,000 more where it loses 5% to 8%.

usage: python3 -I scripts/gate-outcomes.py GATE050 GATE RUNS OUT [DATASET...]        (some 15 minutes a dataset on 4 CPUs)
"""

import json
import math
import multiprocessing
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter

COLUMNS = [f"{who} {when} {what}" for who, times in (("0.5.0", ("first", "end")), ("both judged", ("first", "end")), ("now", ("judged", "end")))
           for when in times for what in ("pass", "fail")] + ["differ on a pass"]


def load(folder):
    full, runs = {}, {}
    with open(os.path.join(folder, "qrels.txt"), encoding="utf-8") as f:
        for line in f:
            q, _, d, grade = line.split()
            full.setdefault(q, {})[d] = int(grade)
    for name in sorted(n for n in os.listdir(folder) if n.endswith(".run")):
        hits = {}
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            for line in f:
                q, _, d, _, score, _ = line.split()
                hits.setdefault(q, []).append((float(score), d))
        runs[name[:-4]] = {q: [d for _, d in sorted(h, reverse=True)[:10]] for q, h in hits.items()}
    return full, runs


def ndcg(judged, top):
    def dcg(grades):
        return sum(max(g, 0) / math.log2(i + 2) for i, g in enumerate(grades))

    ideal = dcg(sorted((g for g in judged.values() if g > 0), reverse=True)[:10])
    return dcg([judged.get(d, 0) for d in top]) / ideal if ideal else 0.0


class Team:
    """The queries of a draw, under IDs of their own, with what is judged for each."""

    def __init__(self, serving, candidate):
        self.runs, self.queries, self.lines, self.qrels = (serving, candidate), [], ([], []), []

    def add(self, q, both):
        i, tops = len(self.queries), [run.get(q, []) for run in self.runs]
        self.queries.append(q)
        for top, lines in zip(tops, self.lines):
            lines.extend(f"k{i:04d} Q0 {d} {n} {101 - n} r\n" for n, d in enumerate(top, 1))
        for d in dict.fromkeys(tops[0] + (tops[1] if both else [])):
            self.judge(i, d)

    def judge(self, i, d):
        self.qrels.append(f"k{i:04d} 0 {d} {FULL[self.queries[i]].get(d, 0)}\n")

    def ask(self, gate):
        for name, lines in zip("qbc", (self.qrels, *self.lines)):
            with open(os.path.join(TMP, name), "w", encoding="utf-8") as f:
                f.writelines(lines)
        q, b, c, out = (os.path.join(TMP, n) for n in "qbcr")
        p = subprocess.run([gate, "-qrels", q, "-baseline", b, "-candidate", c, "-out", out, "-worst", "0"], capture_output=True, text=True)
        if p.returncode not in (0, 2, 3):
            raise RuntimeError(p.stderr)
        with open(out, encoding="utf-8") as f:
            return json.load(f)


def follow(gate, team, fresh):
    """The verdict at the first look, before a query is added, and at the end."""
    first = judged = None
    while True:
        report = team.ask(gate)
        verdict, todo = report["verdict"], report.get("to_judge") or []
        first = first or verdict
        if verdict == "cannot tell" and todo:
            for u in todo[:300]:
                team.judge(int(u["qid"][1:]), u["document"])
            continue
        judged = judged or verdict
        more = min(report["more_queries"], 1000 - len(team.queries))
        if verdict != "cannot tell" or more <= 0:
            return first, judged, verdict
        for q in fresh[len(team.queries):][:more]:
            team.add(q, True)


def init(folder, old, new):
    global FULL, RUNS, TMP, OLD, NEW
    (FULL, RUNS), TMP, OLD, NEW = load(folder), tempfile.mkdtemp(), old, new


def draw(job):
    x, y, n, seed, k = job
    found = sorted(q for q in FULL if RUNS[x].get(q))
    queries = random.Random(f"{seed}|{x}|{y}|{n}|{k}").choices(found, k=1000)

    def start(both):
        team = Team(RUNS[x], RUNS[y])
        for q in queries[:n]:
            team.add(q, both)
        return team

    old, both, now = follow(OLD, start(False), queries), follow(NEW, start(True), queries), follow(NEW, start(False), queries)
    seen = old[0], old[2], both[0], both[2], now[1], now[2]
    out = [v == what for v in seen for what in ("pass", "fail")]
    return x, y, n, out + [any((a == "pass") != (b == "pass") for a, b in ((both[1], now[1]), (both[2], now[2])))]


def main(old, new, runs, out, *sets):
    old, new = os.path.abspath(old), os.path.abspath(new)
    with open(out, "w", encoding="utf-8") as f:
        print("dataset", "serving", "candidate", "change", "queries", "draws", *COLUMNS, sep="\t", file=f)
        for data in sets or sorted(os.listdir(runs)):
            folder = os.path.join(runs, data)
            full, systems = load(folder)
            mean = {s: sum(ndcg(full[q], run.get(q, [])) for q in full) / len(full) for s, run in systems.items()}
            change = {(x, y): mean[y] / mean[x] - 1 for x in mean for y in mean if x != y}
            draws = 200 if data in ("scifact", "nfcorpus", "wands") else 100
            jobs = [(x, y, n, "rl060read", k) for x, y in change for n in (50, 100) for k in range(draws)]
            jobs += [(x, y, n, "worse58", k) for (x, y), c in change.items() if -0.08 <= c < -0.05 for n in (50, 100) for k in range(1000)]
            done, counts = Counter(), {}
            with multiprocessing.Pool(4, init, (folder, old, new)) as pool:
                for x, y, n, ends in pool.imap_unordered(draw, jobs, 20):
                    done[x, y, n] += 1
                    counts[x, y, n] = [a + b for a, b in zip(counts.get((x, y, n), [0] * len(ends)), ends)]
            for x, y, n in sorted(done):
                print(data, x, y, f"{100 * change[x, y]:+.2f}%", n, done[x, y, n], *counts[x, y, n], sep="\t", file=f, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
