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


def test_the_real_model_of_own_data():
    """Its answers are counted for 100 queries, and the page names the average and the worst pair."""
    with open(os.path.join(REPO, "results", "gate-judges", "model.tsv"), encoding="utf-8") as f:
        lines = [line.rstrip("\n").split("\t") for line in f]
    about, table = dict(lines[:6]), [dict(zip(lines[6], line)) for line in lines[7:]]
    bad = {judge: [100 * float(r["pass"]) for r in table if (r["judge"], r["queries"], r["class"]) == (judge, "100", WORSE)] for judge in ("person", "model")}
    worst = bad["model"].index(max(bad["model"]))
    with open(os.path.join(REPO, "docs", "OWN-DATA.md"), encoding="utf-8") as f:
        text = f.read()
    for says in (f"judged {int(about['documents']):,} documents of {about['queries']} of these searches",
                 f"called {100 * float(about['right ones found']):.0f}% of the right ones right, and {100 * float(about['wrong ones called right']):.0f}% of the wrong ones too",
                 f"{statistics.mean(bad['model']):.1f}% passed with its judgements and {statistics.mean(bad['person']):.1f}% with a person's. But one of these {len(bad['model'])} changes",
                 f"passed in {bad['model'][worst]:.0f}% of the tries, and in {bad['person'][worst]:.1f}% with a person's"):
        assert says in text, says
