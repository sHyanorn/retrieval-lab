package main

import (
	"fmt"
	"strings"
	"testing"
)

// changed returns n queries of the score base in the serving run, of which the
// first few change by the given amounts and the others by rest.
func changed(n int, base, rest float64, changes ...float64) []pair {
	pairs := make([]pair, n)
	for i := range pairs {
		c := rest
		if i < len(changes) {
			c = changes[i]
		}
		pairs[i] = pair{fmt.Sprintf("q%03d", i), base, base + c}
	}
	return pairs
}

// accepts are the default rules with -max-loss v.
func accepts(t *testing.T, v string) options {
	t.Helper()
	opt := defaults()
	if err := opt.maxLoss.Set(v); err != nil {
		t.Fatal(err)
	}
	return opt
}

// The three verdicts of D095 and their edges.
func TestVerdicts(t *testing.T) {
	// Half of the queries gain 0.1 and half lose it, for an interval even around 0.
	half := func(n int) []pair {
		return changed(n, 0.5, 0.1, repeated(-0.1, n/2)...)
	}
	for _, c := range []struct {
		name  string
		pairs []pair
		loss  string // -max-loss, or "" without it
		want  string
		more  int
		says  string
	}{
		// The interval of 100 queries is [-0.0199, +0.0199], that of 50 [-0.0287, +0.0287].
		{"within the default of 5%", half(100), "", pass, 0, "the average search changed by +0.0000, the 95% interval reaches down to -0.0199, and a loss of at most 0.0250 is accepted (5% of 0.5000, the default of -max-loss)\n"},
		{"too few queries", half(50), "", cannotTell, 82, "reaches down to -0.0287, and a loss of at most 0.0250 is accepted (5% of 0.5000, the default of -max-loss); about 82 more judged queries like these would settle it either way\n"},
		{"the same with a larger share", half(50), "6%", pass, 0, "a loss of at most 0.0300 is accepted (-max-loss 6% of 0.5000)\n"},
		{"the same with a larger number", half(50), "0.03", pass, 0, "a loss of at most 0.0300 is accepted (-max-loss 0.03)\n"},
		{"the lower end equal to the loss", half(100), "0.0199", pass, 0, "reaches down to -0.0199, and a loss of at most 0.0199"},
		{"the lower end one step below it", half(100), "0.0198", cannotTell, 110, "reaches down to -0.0199, and a loss of at most 0.0198"},
		// Equal changes give a point.
		{"nothing changes", changed(6, 0.5, 0), "", pass, 0, "reaches down to +0.0000"},
		{"nothing changes, no loss accepted", changed(6, 0.5, 0), "0", pass, 0, "a loss of at most 0.0000 is accepted (-max-loss 0)\n"},
		{"every query loses a little", changed(6, 0.5, -0.01), "", fail, 0, "ends at -0.0100, below 0; -max-loss 5% accepts a loss this small\n"},
		{"the same, accepted", changed(6, 0.5, -0.01), "5%", pass, 0, "reaches down to -0.0100"},
		{"every query loses the loss accepted", changed(40, 1, -0.05), "0.05", pass, 0, "reaches down to -0.0500, and a loss of at most 0.0500"},
		{"every query loses more", changed(40, 1, -0.05), "0.04", fail, 0, "ends at -0.0500, below -0.04 (-max-loss)\n"},
		{"every query loses more than the share", changed(40, 0.5, -0.02), "3%", fail, 0, "ends at -0.0200, below -0.015 (-max-loss)\n"},
		{"a proven loss above the default", changed(40, 1, -0.06), "", fail, 0, "ends at -0.0600, below 0\n"},
		// A loss that is proven, and may be above the one accepted.
		{"proven, and too large or not", changed(40, 0.5, -0.02, repeated(0, 20)...), "0.01", cannotTell, 1000000, "; about 1000000 more judged queries like these would settle it either way\n"},
		// Fewer than 6 queries never pass, but they can fail.
		{"one query", changed(1, 0.5, 0), "", cannotTell, 0, "1 queries are too few for a pass; judge 100 or more\n"},
		{"five queries that gain", changed(5, 0.5, 0.3), "", cannotTell, 0, "5 queries are too few for a pass; judge 100 or more\n"},
		{"two queries that lose", changed(2, 0.5, -0.1), "", fail, 0, ""},
		// The mean itself lies below the accepted loss.
		{"mostly worse", changed(20, 0.5, 0, 0.4, -0.4, -0.4, -0.4), "", cannotTell, 0, "; more judged queries like these would probably not pass it, so treat this as a failure\n"},
		// The sign test fails a candidate whose mean would pass.
		{"six large drops", changed(200, 0.5, 0.1, repeated(-0.5, 6)...), "", fail, 0, "searches that got much worse: 6, against 0"},
	} {
		opt := defaults()
		if c.loss != "" {
			opt = accepts(t, c.loss)
		}
		rep := compare(c.pairs, nil, nil, nil, nil, opt)
		summary := summaryText(rep)
		if rep.Verdict != c.want || rep.Pass != (c.want == pass) || rep.MoreQueries != c.more || !strings.Contains(summary, "gate: "+c.want+": ") || !strings.Contains(summary, c.says) {
			t.Errorf("%s: verdict %s, %d more queries, want %s, %d and %q\n%s", c.name, rep.Verdict, rep.MoreQueries, c.want, c.more, c.says, summary)
		}
	}
}

// A group whose interval reaches below the accepted loss leaves the pass to the
// whole, and the line names the group whose interval reaches lowest.
func TestGroupsLeaveThePassToTheWhole(t *testing.T) {
	pairs := changed(200, 0.5, 0.01, repeated(-0.2, 3)...)
	groups := map[string][]string{}
	for i, p := range pairs {
		name := "rest"
		if i < 10 {
			name = "few"
		}
		groups[name] = append(groups[name], p.QID)
	}
	rep := compare(pairs, groups, nil, nil, nil, defaults())
	want := fmt.Sprintf("is accepted (5%% of 0.5000, the default of -max-loss); in group few the interval reaches down to %+.4f\n", rep.Groups[0].Interval[0])
	if summary := summaryText(rep); rep.Verdict != pass || rep.Groups[0].Interval[0] > -0.1 || !strings.HasSuffix(summary, want) {
		t.Errorf("verdict %s, want a pass that ends with %q\n%s", rep.Verdict, want, summary)
	}
}

// With runs of rebuilds the accepted loss is at least what a rebuild loses.
func TestRebuildsRaiseTheAcceptedLoss(t *testing.T) {
	pairs := changed(50, 0.5, 0.1, repeated(-0.1, 25)...) // down to -0.0287
	serving := repeated(0.5, 50)
	for _, c := range []struct {
		rebuilt float64
		loss    string
		want    string
		says    string
	}{
		{0.48, "5%", cannotTell, "0.0250 is accepted (-max-loss 5% of 0.5000)"},
		{0.47, "5%", pass, "0.0300 is accepted (the rebuild floor's change)"},
		{0.47, "0.04", pass, "0.0400 is accepted (-max-loss 0.04)"},
	} {
		rebuilds := &baselines{[]string{"serving", "rebuild"}, [][]float64{serving, repeated(c.rebuilt, 50)}}
		rep := compare(pairs, nil, nil, nil, rebuilds, accepts(t, c.loss))
		if summary := summaryText(rep); rep.Verdict != c.want || !strings.Contains(summary, c.says) {
			t.Errorf("a rebuild at %g, -max-loss %s: %s, want %s and %q\n%s", c.rebuilt, c.loss, rep.Verdict, c.want, c.says, summary)
		}
	}
}

// -min-change of gate-v0.4.0 is an error that says what to write, whatever its
// value and before any file is read, and so is a -max-loss that is no loss.
func TestMinChangeNamesMaxLoss(t *testing.T) {
	absent := map[string]string{"qrels": "no-qrels", "baseline": "no-baseline", "candidate": "no-candidate"}
	for v, want := range map[string]string{
		"-0.02": "write -max-loss 0.02 in place of -min-change -0.02; it fails the same candidates, and passes one only when the queries show that it loses no more; 0.02 can be a large loss where scores are low, so if in doubt write -max-loss 5%\n",
		"-1e-2": "write -max-loss 0.01 in place of -min-change -1e-2;",
		"-3":    "write -max-loss 1 in place of -min-change -3;",
		"0":     "0 was its default, so leave it out;",
		"0.01":  "write -max-loss 0, which passes it only when the interval of the change does not reach below 0; -min-change 0.01 failed only a candidate proven to gain less than 0.01,",
		"":      "-max-loss 0.02 accepts a loss of 0.02 in the mean",
	} {
		code, _, summary := gateRun(t, absent, "-min-change", v)
		if code != 1 || !strings.HasPrefix(summary, "gate: -min-change is gone: ") || !strings.Contains(summary, want) || strings.Count(summary, "\n") != 1 {
			t.Errorf("-min-change %q: exit %d, stderr %q, want %q", v, code, summary, want)
		}
	}
	for _, v := range []string{"-0.02", "1.5", "5", "101%", "-1%", "NaN", "NaN%", "Inf", "a", "%", ""} {
		if code, _, summary := gateRun(t, absent, "-max-loss", v); code != 1 || !strings.Contains(summary, "want a loss in the mean nDCG@k from 0 to 1, such as 0.02, or a share of the baseline's mean, such as 3%") {
			t.Errorf("-max-loss %q: exit %d, stderr %q", v, code, summary)
		}
	}
}

func repeated(v float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = v
	}
	return out
}
