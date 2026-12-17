"""How many NQ queries a rebuild of the HNSW index moves, counted by cmd/gate's rules (D066).

Two builds of one model with the same M, efConstruction and ef that differ only in their seed
(docs/PREREGISTRATION.md, Section 6, seeds 1 to 4) are compared as a baseline and a candidate, in
each of the 12 ordered pairs, on NQ at ef 100: HNSW alone (m16-efc200-s<seed>/ef100.tsv) and BM25
fused with it by RRF (rrf-s<seed>-ef100.tsv). The per-query nDCG@10 comes from step 6's files of
release study-files: the part step6-perquery.tar.gz.001 and its list step6-perquery.contents.tsv
are checked against the sizes and SHA-256 of results/export/manifest.tsv, downloaded into DIR when
they are not there, and every member read is checked against the list. The archive is read as a
stream; nothing is unpacked.

The rules are cmd/gate's: two scores are equal when they print the same to four decimals, and a
query is worse by at least 0.5 when its printed scores differ by at least 0.5000. The change is the
candidate's mean minus the baseline's. A last line compares gte over the hybrid's top 20 with the
hybrid, from the committed results/rerank/perquery, as cmd/gate's test does.

Writes results/gate-noise.tsv (or OUT): kind, model, dataset, baseline, candidate, queries, better,
equal, worse, worse_by_0.5, change. Standard library only; run with python3 -I.

usage: python3 -I scripts/gate-noise.py DIR [OUT]
"""

import csv
import hashlib
import io
import itertools
import os
import sys
import tarfile
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE = "https://github.com/sHyanorn/retrieval-lab/releases/download/study-files/"
PART = "step6-perquery.tar.gz.001"
LIST = "step6-perquery.contents.tsv"
DATASET = "nq"
SEEDS = (1, 2, 3, 4)
EF = 100
DROP = 0.5
HEADER = ("kind", "model", "dataset", "baseline", "candidate", "queries", "better", "equal", "worse", "worse_by_0.5", "change")


def printed(v):
    """v in units of 0.0001 as "%.4f" prints it, as cmd/gate's printed."""
    return int(f"{v:.4f}".replace(".", ""))


def read(f):
    """{query ID: nDCG@10} of a per-query file (columns qid and ndcg_cut_10)."""
    return {r["qid"]: float(r["ndcg_cut_10"]) for r in csv.DictReader(f, delimiter="\t")}


def compare(base, cand, drop=DROP):
    """(queries, better, equal, worse, worse by at least drop, change in the mean), as cmd/gate counts them."""
    if set(base) != set(cand):
        raise ValueError("the two files hold different queries")
    better = equal = worse = big = 0
    for q in sorted(base):
        b, c = printed(base[q]), printed(cand[q])
        if c > b:
            better += 1
        elif c == b:
            equal += 1
        else:
            worse += 1
            if b - c >= printed(drop):
                big += 1
    n = len(base)
    return n, better, equal, worse, big, sum(cand[q] - base[q] for q in base) / n


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(d, name, size, digest):
    """d/name, downloaded if missing, with the size and SHA-256 of the manifest."""
    path = os.path.join(d, name)
    if not os.path.exists(path):
        tmp = path + ".part"
        with urllib.request.urlopen(RELEASE + name, timeout=600) as r, open(tmp, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        os.replace(tmp, path)
    if os.path.getsize(path) != size or sha256(path) != digest:
        raise SystemExit(f"{path}: size or SHA-256 differs from results/export/manifest.tsv")
    return path


def main(argv):
    if not 1 <= len(argv) <= 2:
        raise SystemExit(__doc__.rsplit("usage: ", 1)[1])
    d = argv[0]
    out = argv[1] if len(argv) == 2 else os.path.join(REPO, "results", "gate-noise.tsv")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(REPO, "results", "export", "manifest.tsv"), encoding="utf-8") as f:
        manifest = {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f, delimiter="\t")}
    part = fetch(d, PART, *manifest[PART])
    with open(fetch(d, LIST, *manifest[LIST]), encoding="utf-8") as f:
        listed = {ln[66:].rstrip("\n"): ln[:64] for ln in f}

    models = sorted({p.split("/")[1] for p in listed if p.startswith("study/") and p.split("/")[2] == DATASET})
    if len(models) != 8:
        raise SystemExit(f"{LIST}: {len(models)} models on {DATASET}, want 8")
    names = {}
    for m in models:
        for s in SEEDS:
            names[f"study/{m}/{DATASET}/m16-efc200-s{s}/ef{EF}.tsv"] = ("hnsw", m, s)
            names[f"study/{m}/{DATASET}/rrf-s{s}-ef{EF}.tsv"] = ("rrf", m, s)
    runs = {}
    with tarfile.open(part, "r:gz") as tar:
        for member in tar:
            if member.name not in names:
                continue
            raw = tar.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() != listed[member.name]:
                raise SystemExit(f"{member.name}: SHA-256 differs from {LIST}")
            runs[names[member.name]] = read(io.StringIO(raw.decode("utf-8")))
    if len(runs) != len(names):
        raise SystemExit(f"{PART}: {len(names) - len(runs)} files missing")

    rows = []
    for kind in ("hnsw", "rrf"):
        for m in models:
            for a, b in itertools.permutations(SEEDS, 2):
                rows.append((kind, m, DATASET, f"s{a}-ef{EF}", f"s{b}-ef{EF}", *compare(runs[(kind, m, a)], runs[(kind, m, b)])))
    pq = os.path.join(REPO, "results", "rerank", "perquery")
    with open(os.path.join(pq, f"{DATASET}.hybrid.tsv"), encoding="utf-8") as f:
        base = read(f)
    with open(os.path.join(pq, f"{DATASET}.hybrid.gte-k20.tsv"), encoding="utf-8") as f:
        cand = read(f)
    rows.append(("rerank", "-", DATASET, "hybrid", "gte-k20", *compare(base, cand)))
    with open(out, "w", encoding="utf-8") as f:
        f.write("\t".join(HEADER) + "\n")
        f.writelines("\t".join(map(str, r[:-1])) + f"\t{r[-1]:+.4f}\n" for r in rows)
    print(f"{len(rows)} lines written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
