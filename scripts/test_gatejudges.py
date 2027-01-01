"""The tables on judges of docs/OWN-DATA.md, from the counts of scripts/gate-judges.py in results/gate-judges."""

import csv
import os
import statistics

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORSE, BETTER = "a loss above 5%", "a gain above 5%"


def rows(name):
    with open(os.path.join(REPO, "results", "gate-judges", name + ".tsv"), encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_tables_of_own_data():
    rates, pools = rows("rates"), rows("pools")
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        text = f.read()

    def share(judge, k, queries, change, verdict):
        return 100 * statistics.mean(float(r[verdict]) for r in rates if (r["judge"], r["k"], r["queries"], r["class"]) == (judge, str(k), str(queries), change))

    for queries in (50, 100, 200):
        for k, depth in ((5, "`-k 5`"), (10, "10")):
            documents = queries * statistics.mean(float(r["documents a query"]) for r in pools if r["k"] == str(k))
            hours = documents * 15 / 3600
            got = [share("person", k, queries, *what) for what in ((BETTER, "pass"), (WORSE, "fail"), (WORSE, "pass"))]
            assert f"| {queries} | {depth} | {documents:,.0f} | {hours:.{int(hours < 10)}f} | {got[0]:.0f}% | {got[1]:.0f}% | {got[2]:.1f}% |\n" in text
    sides = {}
    for r in rows("sides"):
        sides.setdefault(r["judge"], []).append([float(r[f"right, {side} alone"]) for side in ("candidate's", "serving run's")])
    found = {judge: [f"{100 * statistics.mean(x):.0f}%" for x in zip(*v)] for judge, v in sides.items()}
    for judge, name in {"person": "a person", "random": "errs at random", "new slight": "finds {} of the right documents that only the new search has, and {} of those that only the old one has".format(*found["new slight"]),
                        "new mild": "finds {} and {} of them".format(*found["new mild"]), "old weak": "finds {1} and {0} of them".format(*found["new weak"])}.items():
        bad, good = (share(judge, 10, 100, what, "pass") for what in (WORSE, BETTER))
        assert f"| {name} | {bad:.{int(bad < 10)}f}% | {good:.0f}% |\n" in text, (name, bad, good)
