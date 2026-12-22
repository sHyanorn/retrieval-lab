"""What the gate's default rule on large drops fails, against gate-v0.1.0's (D082).

Without -max-drops, cmd/gate fails a candidate when the queries worse by at least 0.5 significantly
outnumber those better by at least 0.5, one-sided exact sign test with p at most 0.025; gate-v0.1.0
failed it when there was one such drop, as -max-drops 0 does. Both also fail it when the upper end
of the interval of the change in the mean is below 0. This compares the two on:

- rerank: every ordered pair of two systems of one dataset in results/rerank/perquery, the per-query
  nDCG@10 of the first stages and the reranked runs. mean is better when the paired t 95% interval
  of the change lies above 0, worse when it lies below, else undecided.
- hnsw and rrf: the 192 ordered pairs of two HNSW builds of results/gate-noise.tsv that differ only in
  their seed. The file holds no score of a query, so the verdicts are the rule on the drops alone;
  the gains from one build to another are the drops from the other to it.

Writes results/gate-default.tsv (or OUT): kind, model, dataset, baseline, candidate, queries, change,
low and high (the interval), mean, drops, gains, p, max_drops_0 and default (fail or pass), and
prints the counts. Standard library only; run with python3 -I.

usage: python3 -I scripts/gate-default.py [OUT]
"""

import collections
import csv
import fractions
import glob
import importlib.util
import itertools
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
spec = importlib.util.spec_from_file_location("gatenoise", os.path.join(HERE, "gate-noise.py"))
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

LEVEL = 0.025
HEADER = ("kind", "model", "dataset", "baseline", "candidate", "queries", "change", "low", "high", "mean",
          "drops", "gains", "p", "max_drops_0", "default")


def sign_test_p(drops, gains):
    """The chance that at least drops of drops + gains fair coins fall one way."""
    n = drops + gains
    return float(fractions.Fraction(sum(math.comb(n, i) for i in range(drops, n + 1)), 2**n))


def t_quantile(df):
    """The 0.975 quantile of Student's t with df degrees of freedom, as eval.tQuantile975 finds it."""

    def within(t):
        cos2, total, term = df / (df + t * t), 0.0, 1.0
        for k in range(1 + df % 2, df, 2):
            total += term
            term *= cos2 * k / (k + 1)
        if df % 2 == 0:
            return t / math.sqrt(df + t * t) * total
        root = math.sqrt(df)
        return 2 / math.pi * (math.atan(t / root) + t * root / (df + t * t) * total)

    low, high = 0.0, 16.0
    while low < (mid := (low + high) / 2) < high:
        low, high = (mid, high) if within(mid) < 0.95 else (low, mid)
    return high


def interval(base, cand, t):
    """The change in the mean and its paired t 95% interval, t the quantile."""
    d = [cand[q] - base[q] for q in base]
    n = len(d)
    mean = math.fsum(d) / n
    half = t * math.sqrt(math.fsum((x - mean) ** 2 for x in d) / (n - 1) / n)
    return mean, mean - half, mean + half


def verdict(failed):
    return "fail" if failed else "pass"


def rerank_rows():
    systems = collections.defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(RESULTS, "rerank", "perquery", "*.tsv"))):
        dataset, system = os.path.basename(path)[: -len(".tsv")].split(".", 1)
        with open(path, encoding="utf-8") as f:
            systems[dataset][system] = G.read(f)
    for dataset, runs in systems.items():
        t = t_quantile(len(next(iter(runs.values()))) - 1)
        for a, b in itertools.permutations(runs, 2):
            n, _, _, _, drops, _ = G.compare(runs[a], runs[b])
            gains = G.compare(runs[b], runs[a])[4]
            change, low, high = interval(runs[a], runs[b], t)
            p, worse = sign_test_p(drops, gains), high < 0
            yield ("rerank", "-", dataset, a, b, n, f"{change:+.4f}", f"{low:+.4f}", f"{high:+.4f}",
                   "better" if low > 0 else "worse" if worse else "undecided", drops, gains, f"{p:.3g}",
                   verdict(drops > 0 or worse), verdict(p <= LEVEL or worse))


def rebuild_rows():
    with open(os.path.join(RESULTS, "gate-noise.tsv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["kind"] != "rerank"]
    drops = {(r["kind"], r["model"], r["baseline"], r["candidate"]): int(r["worse_by_0.5"]) for r in rows}
    for r in rows:
        d, g = (drops[r["kind"], r["model"], x, y] for x, y in ((r["baseline"], r["candidate"]), (r["candidate"], r["baseline"])))
        p = sign_test_p(d, g)
        yield (r["kind"], r["model"], r["dataset"], r["baseline"], r["candidate"], r["queries"], r["change"], "-", "-", "-",
               d, g, f"{p:.3g}", verdict(d > 0), verdict(p <= LEVEL))


def main(argv):
    if len(argv) > 1:
        raise SystemExit(__doc__.rsplit("usage: ", 1)[1])
    out = argv[0] if argv else os.path.join(RESULTS, "gate-default.tsv")
    rows = [*rerank_rows(), *rebuild_rows()]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines("\t".join(map(str, r)) + "\n" for r in (HEADER, *rows))
    counts = collections.defaultdict(collections.Counter)
    for r in rows:
        counts[r[0], r[9]].update({"pairs": 1, "max_drops_0": r[13] == "fail", "default": r[14] == "fail"})
    for (kind, mean), c in counts.items():
        print(f"{kind} {mean}: {c['pairs']} pairs, {c['max_drops_0']} fail with -max-drops 0, {c['default']} by default")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
