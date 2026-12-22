"""Tests of scripts/gate-noise.py: its rules are cmd/gate's, and results/gate-noise.tsv holds the
figures D066 and docs/GATE.md cite. Committed files only; nothing is downloaded."""

import csv
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("gatenoise", os.path.join(HERE, "gate-noise.py"))
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def perquery(name):
    with open(os.path.join(REPO, "results", "rerank", "perquery", name), encoding="utf-8") as f:
        return G.read(f)


def results():
    with open(os.path.join(REPO, "results", "gate-noise.tsv"), encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


# The counts of cmd/gate's TestNQHybridAgainstGte, from the same committed files.
def test_nq_hybrid_against_gte_as_the_gate_counts():
    n, better, equal, worse, big, change = G.compare(perquery("nq.hybrid.tsv"), perquery("nq.hybrid.gte-k20.tsv"))
    assert f"{n} {better} {equal} {worse} {big} {change:+.4f}" == "3452 1448 1455 549 83 +0.1123"


# cmd/gate's TestEqualAtFourDecimals.
def test_equal_at_four_decimals():
    n, better, equal, worse, big, _ = G.compare({"a": 0.50001, "b": 0.7, "c": 0.3}, {"a": 0.50004, "b": 0.2, "c": 0.30006})
    assert (n, better, equal, worse, big) == (3, 1, 1, 1, 1)


def test_drops_are_counted_at_four_decimals():
    assert G.compare({"a": 1.0}, {"a": 0.50006})[4] == 0
    assert G.compare({"a": 1.0}, {"a": 0.50004})[4] == 1
    assert G.compare({"a": 1.0}, {"a": 0.5})[4] == 1


def test_results_file_holds_the_cited_figures():
    rows = results()
    gte = [r for r in rows if r["kind"] == "rerank"]
    assert [(r["candidate"], r["queries"], r["better"], r["equal"], r["worse"], r["worse_by_0.5"], r["change"]) for r in gte] == [
        ("gte-k20", "3452", "1448", "1455", "549", "83", "+0.1123")]

    def drops(kind, model=None):
        return [int(r["worse_by_0.5"]) for r in rows if r["kind"] == kind and model in (None, r["model"])]

    bge = drops("rrf", "BAAI_bge-base-en-v1.5")
    assert (len(bge), min(bge), max(bge)) == (12, 13, 33)
    every = drops("rrf")
    assert (len(every), min(every), max(every)) == (96, 5, 48)
    hnsw = drops("hnsw")
    assert (len(hnsw), min(hnsw), max(hnsw)) == (96, 7, 78)
    assert max(abs(float(r["change"])) for r in rows if r["kind"] == "rrf") == 0.004
