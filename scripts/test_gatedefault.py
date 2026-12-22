"""Tests of scripts/gate-default.py: it writes the committed results/gate-default.tsv, whose verdicts
cmd/gate's TestDefaultRuleOnTheCommittedRuns holds to the gate's own. Committed files only."""

import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gatedefault", os.path.join(HERE, "gate-default.py"))
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def test_writes_the_committed_file(tmp_path):
    out = tmp_path / "gate-default.tsv"
    assert D.main([str(out)]) == 0
    with open(os.path.join(D.RESULTS, "gate-default.tsv"), "rb") as f:
        assert out.read_bytes() == f.read()


# Six drops against no gain fail and five pass; 16 of 19 is ArguAna's pair that D082 names.
def test_sign_test():
    assert [D.sign_test_p(*c) for c in ((6, 0), (5, 0), (0, 0), (3, 1), (16, 3))] == [1 / 64, 1 / 32, 1, 5 / 16, 1160 / 2**19]
