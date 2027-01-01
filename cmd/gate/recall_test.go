package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// answers writes qrels with one relevant document for each of n queries and a
// run of depth documents for each: places has the place of the relevant one, and
// a query that it lacks finds none.
func answers(n, depth int, places map[int]int) (qrels, run string) {
	var q, r strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&q, "q%03d 0 d%d 1\n", i, i)
		for p := 1; p <= depth; p++ {
			doc := fmt.Sprintf("x%d", (7*i+p)%997)
			if places[i] == p {
				doc = fmt.Sprintf("d%d", i)
			}
			fmt.Fprintf(&r, "q%03d Q0 %s %d %d t\n", i, doc, p, 1000-p)
		}
	}
	return q.String(), r.String()
}

// at gives the queries from first to last their relevant document at place.
func at(places map[int]int, place, first, last int) map[int]int {
	out := map[int]int{}
	for i, p := range places {
		out[i] = p
	}
	for i := first; i <= last; i++ {
		if out[i] = place; place == 0 {
			delete(out, i)
		}
	}
	return out
}

// The gate's Recall is trec_eval's recall.k: every grade above 0 counts the same,
// one below 0 counts nothing, and all relevant documents divide, more than k too.
func TestRecallIsTrecEvals(t *testing.T) {
	judged := map[string]int{"a": 2, "b": 1, "c": 1, "d": 3, "e": 0, "f": -1}
	var hits []eval.Hit
	for i, doc := range strings.Split("eafxbd", "") {
		hits = append(hits, eval.Hit{DocID: doc, Score: float64(-i)})
	}
	for k, want := range map[int]float64{1: 0, 2: 0.25, 3: 0.25, 5: 0.5, 6: 0.75, 20: 0.75} {
		opt := recallOptions(t, k)
		got := opt.score(opt.gains(eval.Qrels{"q": judged})["q"], hits)
		if got != want || got != eval.Recall(judged, hits, k) {
			t.Errorf("Recall@%d is %v, want %v, as eval.Recall's %v", k, got, want, eval.Recall(judged, hits, k))
		}
	}
}

// The three verdicts with one right passage a query, whole first and last lines.
func TestRecallVerdicts(t *testing.T) {
	for _, c := range []struct {
		name                   string
		queries, found         int // of the baseline
		lost, gained           int
		code                   int
		first, last, elsewhere string
	}{
		{"pass", 100, 89, 2, 6, 0,
			"gate: 100 queries, Recall@20 0.8900 to 0.9300, change +0.0400 [-0.0221, +0.1005]; 6 better, 92 equal, 2 worse, 2 lost every relevant document, 6 found a first one",
			"gate: pass: the average search changed by +0.0400, the 95% interval reaches down to -0.0221, and a loss of at most 0.0445 is accepted (5% of 0.8900, the default of -max-loss), which lets the share missed rise from 0.1100 to 0.1545",
			"gate: sign test of the 2 queries that lost every relevant document against the 6 that found a first one: p 0.965, above 0.025"},
		{"fail", 100, 93, 9, 1, 2,
			"gate: 100 queries, Recall@20 0.9300 to 0.8500, change -0.0800 [-0.1443, -0.0125]; 1 better, 90 equal, 9 worse, 9 lost every relevant document, 1 found a first one",
			"gate: fail: the average search got worse: from 0.9300 to 0.8500 on Recall@20's scale from 0 to 1, a change of -0.0800 whose 95% interval ends at -0.0125, below 0",
			"gate: fail: searches that lost every relevant document from the top 20: 9, against 1 that found a first one (sign test, p 0.0107, at most 0.025)"},
		{"cannot tell", 50, 45, 1, 2, 3,
			"gate: 50 queries, Recall@20 0.9000 to 0.9200, change +0.0200 [-0.0678, +0.1062]; 2 better, 47 equal, 1 worse, 1 lost every relevant document, 2 found a first one",
			"gate: cannot tell: the average search changed by +0.0200, the 95% interval reaches down to -0.0678, and a loss of at most 0.0450 is accepted (5% of 0.9000, the default of -max-loss), which lets the share missed rise from 0.1000 to 0.1450; about 130 more judged queries like these would settle it either way", ""},
		// docs/GATE.md: too few for a candidate that finds the answer of every one.
		{"30 queries, all found", 30, 27, 0, 3, 3, "", "", "[-0.0469, +0.2344]"},
	} {
		before := at(nil, 3, 1, c.found)
		after := at(at(before, 0, 1, c.lost), 7, c.found+1, c.found+c.gained)
		q, base := answers(c.queries, 20, before)
		_, cand := answers(c.queries, 20, after)
		code, rep, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": base, "candidate": cand}), "-metric", "recall@20")
		lines := strings.Split(strings.TrimSpace(summary), "\n")
		if code != c.code || c.first != "" && lines[0] != c.first || c.last != "" && lines[len(lines)-1] != c.last || !strings.Contains(summary, c.elsewhere) {
			t.Errorf("%s: exit %d, want %d\n%s", c.name, code, c.code, summary)
		}
		if c.name == "pass" { // the example of docs/GATE.md
			says(t, "docs/GATE.md", "\n"+c.first+"\n"+c.last+"\n")
		}
		if rep.Metric != "recall@20" || rep.K != 20 || rep.Drop != 0 || rep.WorseByDrop != c.lost || rep.BetterByDrop != c.gained {
			t.Errorf("%s: report %+v", c.name, rep)
		}
	}
}

// shares returns pairs of Recall for the queries that several relevant documents
// have: n that go from base to cand, and more of them for each further three.
func shares(groups ...float64) []pair {
	var out []pair
	for ; len(groups) > 0; groups = groups[3:] {
		for range int(groups[0]) {
			out = append(out, pair{fmt.Sprintf("q%03d", len(out)), groups[1], groups[2]})
		}
	}
	return out
}

func TestRecallWithSeveralRelevantDocuments(t *testing.T) {
	for _, c := range []struct {
		name  string
		pairs []pair
		want  string
		says  string
	}{
		// The two further queries are as large as the largest that there is: of 1,
		// they would hold back every candidate of a search that finds a tenth, and
		// of the average, let one through that lost its few queries of 1 (D113).
		{"every query finds a tenth, as before", shares(70, 0.1, 0.1), pass, "[-0.0039, +0.0039]"},
		{"and one finds all", shares(1, 1, 1, 69, 0.1, 0.1), cannotTell, "[-0.0394, +0.0394]"},
		{"and with none found", shares(70, 0, 0), cannotTell, "[-0.0394, +0.0394]"},
		// Six queries lose two of five, all that they had, while the others gain one.
		{"few lose all, the average rises", shares(6, 0.4, 0, 94, 0.4, 0.6), fail, "lost every relevant document from the top 10: 6, against 0"},
		{"few lose half, the average rises", shares(6, 1, 0.5, 94, 0.4, 0.6), pass, "0 lost every relevant document"},
	} {
		rep := compare(c.pairs, nil, nil, nil, nil, recallOptions(t, 10))
		if summary := summaryText(rep); rep.Verdict != c.want || !strings.Contains(summary, c.says) {
			t.Errorf("%s: %s, want %s and %q\n%s", c.name, rep.Verdict, c.want, c.says, summary)
		}
	}
	pairs := shares(1, 0.4, 0, 99, 0.6, 0.8)
	// -max-drops counts the queries that lost all.
	opt := recallOptions(t, 10)
	opt.countRule, opt.maxDrops = true, 0
	if rep := compare(pairs, nil, nil, nil, nil, opt); rep.Verdict != fail || rep.Failures[0] != "searches that lost every relevant document from the top 10: 1, more than -max-drops 0" {
		t.Errorf("-max-drops 0: %s, %q", rep.Verdict, rep.Failures)
	}
}

// With one relevant document a query the interval is Bonett and Price's for a
// difference of paired shares, in its form with t in place of the normal quantile.
func TestRecallIntervalIsBonettAndPrices(t *testing.T) {
	pairs := shares(5, 1, 0, 9, 0, 1, 70, 1, 1, 16, 0, 0)
	s := summarize(pairs, lostAll, level)
	const n, lost, gained = 102.0, 6 / 102.0, 10 / 102.0
	half := 1.98373 * math.Sqrt((lost+gained-(gained-lost)*(gained-lost))/(n-1)) // the 0.975 quantile of t with 101 degrees of freedom
	if math.Abs(s.Interval[0]-(gained-lost-half)) > 1e-5 || math.Abs(s.Interval[1]-(gained-lost+half)) > 1e-5 || s.Change != s.Candidate-s.Baseline || math.Abs(s.Change-0.04) > 1e-12 {
		t.Fatalf("change %v, interval %v, want +0.04 and %v to %v", s.Change, s.Interval, gained-lost-half, gained-lost+half)
	}
}

// A run that lacks a query for which the baseline found a relevant document fails,
// as one that was cut short does. One that says that it found nothing has lost one
// query.
func TestRecallOfAQueryWithoutResults(t *testing.T) {
	q, base := answers(140, 10, at(nil, 9, 1, 140))
	lacks, _, _ := strings.Cut(base, "q140 ")
	for _, c := range []struct {
		name, cand string
		code       int
		says       string
	}{
		{"not run", lacks, 2, "gate: fail: searches that the candidate's run lacks, with good results in the baseline's: 1, q140; each had a relevant document in the top 10; run them again if they were left out or the search failed; only where it ran and found nothing, write the line \"q140 Q0 none 1 0 none\", or \"q140\": {} in JSON, which scores 0\n"},
		{"found nothing", lacks + "q140 Q0 none 1 0 none\n", 0, "gate: 1 queries without a result in the candidate run, scored 0: q140\n"},
	} {
		if code, _, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": base, "candidate": c.cand}), "-metric", "recall@10"); code != c.code || !strings.Contains(summary, c.says) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", c.name, code, c.code, c.says, summary)
		}
	}
}

func TestMetricFlag(t *testing.T) {
	q, r := answers(8, 20, at(nil, 1, 1, 8))
	f := files(t, map[string]string{"qrels": q, "baseline": r, "candidate": r})
	for _, c := range []struct {
		args []string
		says string
	}{
		{[]string{"-metric", "ndcg@10"}, "want recall@ and a depth, such as recall@20"},
		{[]string{"-metric", "recall"}, "want recall@ and a depth"},
		{[]string{"-metric", "recall@0"}, "want recall@ and a depth"},
		{[]string{"-metric", "recall@20", "-k", "5"}, "-k and -drop are for nDCG"},
		{[]string{"-drop", "0.3", "-metric", "recall@20"}, "-k and -drop are for nDCG"},
		{[]string{"-drop", "0"}, "-drop 0 is not in (0, 1]"},
	} {
		if code, _, summary := gateRun(t, f, c.args...); code != 1 || !strings.Contains(summary, c.says) {
			t.Errorf("%v: exit %d, want 1 and %q\n%s", c.args, code, c.says, summary)
		}
	}
	// Without the flag the report does not name a measure.
	_, rep, _ := gateRun(t, f)
	if rep.Metric != "" || rep.Drop != 0.5 {
		t.Errorf("without -metric: %q, drop %v", rep.Metric, rep.Drop)
	}
}

// A candidate that finds the same documents passes however few the queries, in
// another order too, and says why. With one other document it needs as many as the
// interval asks for, though no Recall changed.
func TestTheSameDocuments(t *testing.T) {
	q, base := answers(60, 20, at(nil, 3, 1, 54))
	_, again := answers(60, 20, at(nil, 3, 1, 54))
	var turned strings.Builder
	for line := range strings.Lines(base) {
		f := strings.Fields(line)
		place, err := strconv.Atoi(f[3])
		if err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(&turned, "%s Q0 %s %d %d t\n", f[0], f[2], 21-place, place)
	}
	few := func(text string) string { head, _, _ := strings.Cut(text, "q006 "); return head }
	less := strings.Replace(base, "q001 Q0 x27 20 980 t\n", "", 1)
	none := strings.ReplaceAll(q, " 1\n", " 0\n") + "q001 0 other 1\n"
	fewQrels := strings.Join(strings.SplitAfter(q, "\n")[:5], "")
	const same = "gate: pass: the top 20 of every query holds the same documents in both runs; with 60 judged queries, up to 4.9% of all queries may still get others (95% confidence)\n"
	for _, c := range []struct {
		name, qrels, base, cand string
		code                    int
		last                    string
	}{
		{"again", q, base, again, 0, same},
		{"in another order", q, base, turned.String(), 0, same},
		// Two means of 0 compare nothing (D137).
		{"again, and nothing relevant", none, base, again, 3, "gate: cannot tell: neither run has a relevant document in its top 20, so there is nothing to compare; "},
		{"one other document", q, base, strings.Replace(base, " x8 ", " y8 ", 1), 3, "[-0.0460, +0.0460]"},
		{"one document less", q, base, less, 3, ""},
		{"one document more", q, less, base, 3, ""},
		// As nDCG@10 has it for two runs that are the same.
		{"five queries", fewQrels, few(base), few(base), 3, "gate: cannot tell: 5 queries are too few for a pass; judge 100 or more\n"},
	} {
		code, rep, summary := gateRun(t, files(t, map[string]string{"qrels": c.qrels, "baseline": c.base, "candidate": c.cand}), "-metric", "recall@20")
		if code != c.code || rep.Pass != (code == 0) || !strings.Contains(summary, c.last) || code == 0 && rep.MoreQueries != 0 || code != 0 && strings.Contains(summary, "holds the same documents") {
			t.Errorf("%s: exit %d, want %d and %q, %d more queries\n%s", c.name, code, c.code, c.last, rep.MoreQueries, summary)
		}
	}
	// docs/GATE.md, by the chance that none of n queries is among so many of all.
	var upTo []any
	for _, n := range []int{30, 100, 300} {
		_, after, _ := strings.Cut(reason(report{K: 20, Metric: "recall@20", Verdict: pass, same: true, summary: summary{Queries: n, Baseline: 1, Candidate: 1}}), "up to ")
		share, _, _ := strings.Cut(after, "%")
		upTo = append(upTo, share, n)
		if p, err := strconv.ParseFloat(share, 64); err != nil || math.Abs(math.Pow(1-p/100, float64(n))-0.05) > 0.01 {
			t.Errorf("%d queries: %q, %v", n, after, err)
		}
	}
	says(t, "docs/GATE.md", fmt.Sprintf("up to %s%% with %d judged queries, %s%% with %d and %s%% with %d", upTo...))
}

// A run that holds k documents for no query, or for a tenth of them while more than
// half have one lower number, was cut above k, or is of a search that never gives as
// many, and says nothing about Recall@k, whichever run it is. One in which
// lists of many lengths are shorter counts, with a line that says how many.
func TestRunsShorterThanK(t *testing.T) {
	q, whole := answers(40, 20, at(nil, 5, 1, 40))
	f := files(t, map[string]string{"qrels": q, "whole": whole})
	for name, depth := range map[string]func(query int) int{
		"cut":         func(int) int { return 10 },
		"limit":       func(query int) int { return 10 + query%10 },
		"some":        func(query int) int { return 8 + query%13 },
		"four deeper": func(query int) int { return 10 + query/37*10 },
		"five deeper": func(query int) int { return 10 + query/36*10 },
		"half":        func(query int) int { return 9 + min((query+3)/20, 1) + query/37*10 },
	} {
		var out strings.Builder
		for line := range strings.Lines(whole) {
			var query, place int
			if _, err := fmt.Sscanf(line, "q%d Q0 %s %d", &query, new(string), &place); err != nil {
				t.Fatal(err)
			}
			if place <= depth(query) {
				out.WriteString(line)
			}
		}
		f[name] = files(t, map[string]string{name: out.String()})[name]
	}
	says := func(most, queries int) string {
		return fmt.Sprintf("holds at most %[1]d documents for %d of its 40 queries, as a run does that was cut there, so Recall@20 cannot be told from it; write 20 for each query into every run; if this search uses no more than %[1]d on purpose, as a prompt with longer passages does, fill each query up to 20 with made-up documents below its own, such as empty-%[3]d; -metric recall@%[1]d is right only where both searches use no more than %[1]d, and else hides what the other one finds below place %[1]d", most, queries, most+1)
	}
	for _, c := range []struct {
		base, cand, rebuild string
		code                int
		says                string
	}{
		{"cut", "whole", "whole", 1, says(10, 40)},
		{"whole", "cut", "whole", 1, says(10, 40)},
		{"whole", "whole", "cut", 1, says(10, 40)},
		{"whole", "limit", "whole", 1, says(19, 40)},
		{"four deeper", "whole", "whole", 1, says(10, 36)},
		{"five deeper", "whole", "whole", 3, "gate: queries with fewer than 20 results: 35 in the baseline run, 0 in the candidate's"},
		{"half", "whole", "whole", 3, "gate: queries with fewer than 20 results: 36 in the baseline run, 0 in the candidate's"},
		{"whole", "some", "whole", 3, "gate: queries with fewer than 20 results: 0 in the baseline run, 37 in the candidate's; what they leave out counts as not found\n"},
	} {
		g := map[string]string{"qrels": f["qrels"], "baseline": f[c.base], "candidate": f[c.cand]}
		if code, _, summary := gateRun(t, g, "-baseline", f[c.rebuild], "-metric", "recall@20"); code != c.code || !strings.Contains(summary, c.says) {
			t.Errorf("%s, %s, %s: exit %d, want %d and %q\n%s", c.base, c.cand, c.rebuild, code, c.code, c.says, summary)
		}
	}
	// So is a run of one document a query.
	q, _ = answers(40, 20, at(nil, 1, 1, 40))
	_, one := answers(40, 1, at(nil, 1, 1, 40))
	g := files(t, map[string]string{"qrels": q, "baseline": one, "candidate": one})
	if code, _, summary := gateRun(t, g, "-metric", "recall@20"); code != 1 || !strings.Contains(summary, says(1, 40)) {
		t.Errorf("one document: exit %d\n%s", code, summary)
	}
	// The depth that the error names works.
	if code, _, summary := gateRun(t, map[string]string{"qrels": f["qrels"], "baseline": f["cut"], "candidate": f["whole"]}, "-metric", "recall@10"); code != 0 || strings.Contains(summary, "fewer than") {
		t.Errorf("recall@10: exit %d\n%s", code, summary)
	}
}

// D119 holds with Recall. Where one run is cut at k or more and another holds more,
// documents with equal scores change places, and a verdict that turns on it is an
// error. The same documents count as such in the second look too. Below k a line says
// what the cut does, without a lower depth, which would hide what the other run finds.
func TestRecallOfRunsSavedToDifferentDepths(t *testing.T) {
	const n = 20
	judged := ""
	for i := range n {
		judged += fmt.Sprintf("q%[1]d 0 r 1\nq%[1]d 0 u01 0\n", i)
	}
	// saved has r at place 2 of the first with queries, and all below place 1 have one score.
	saved := func(with int, depth func(i int) int) string {
		var b strings.Builder
		for i := range n {
			for place := 1; place <= depth(i); place++ {
				doc := fmt.Sprintf("u%02d", place)
				if place == 2 && i < with {
					doc = "r"
				}
				fmt.Fprintf(&b, "q%d Q0 %s %d %d t\n", i, doc, place, 2-min(place-1, 1))
			}
		}
		return b.String()
	}
	all := func(n int) func(int) int { return func(int) int { return n } }
	old := func(i int) int { return 10 + i/12*i } // 12 queries were saved to 10 documents, and the 8 later ones have 22 to 29
	const equal = "documents with equal scores change places where a run holds more of them"
	for name, c := range map[string]struct {
		baseline, candidate, metric string
		code                        int
		want                        string
	}{
		"a worse candidate saved to 10": {saved(n, all(30)), saved(n/2, all(10)), "recall@10", 1, `and the verdict turns on that: "pass" as they are, "fail" with the first 10 of each; ` + equal},
		"the same search twice":         {saved(n, all(30)), saved(n, all(10)), "recall@10", 0, "which moves the scores and not the verdict; " + equal},
		"below k":                       {saved(n, old), saved(n, all(30)), "recall@20", 2, "gate: the baseline run was cut at 10 documents a query, the candidate run has up to 30, and -metric is recall@20: what the candidate run lists below place 10 counts as a gain; save at least 20 in both, unless the shorter is all that its search finds\n"},
	} {
		f := files(t, map[string]string{"qrels": judged, "baseline": c.baseline, "candidate": c.candidate})
		if code, _, summary := gateRun(t, f, "-metric", c.metric); code != c.code || !strings.Contains(summary, c.want) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", name, code, c.code, c.want, summary)
		}
	}
}

// D116 holds with Recall: documents that nobody has judged come before more queries,
// and a candidate that passes with the same documents has none to judge.
func TestRecallJudgedBeforeMoreQueries(t *testing.T) {
	var q, base, cand strings.Builder
	for i := range 20 {
		fmt.Fprintf(&q, "q%[1]d 0 r 1\nq%[1]d 0 a 0\nq%[1]d 0 b 0\nq%[1]d 0 c 0\n", i)
		for place, doc := range []string{"r", "a", "b", "c", "x"} {
			fmt.Fprintf(&base, "q%d Q0 %s %d %d t\n", i, doc, place+1, 9-place)
			fmt.Fprintf(&cand, "q%d Q0 %s %d %d t\n", i, strings.Replace(doc, "a", "new", 1), place+1, 9-place)
		}
	}
	turned := strings.ReplaceAll(strings.ReplaceAll(base.String(), " r 1 9 ", " r 5 1 "), " x 5 5 ", " x 1 9 ")
	grades := ""
	for i := range 20 {
		grades += fmt.Sprintf("q%[1]d 0 new 0\nq%[1]d 0 x 0\n", i)
	}
	for name, c := range map[string]struct {
		grades, cand string
		code, list   int
		more         bool
		last         string
	}{
		"not judged":         {"", cand.String(), 3, 40, false, "to_judge in the report lists 40 documents that nobody has judged: judge them and gate again before you add queries\n"},
		"judged":             {grades, cand.String(), 3, 0, true, "more judged queries like these would settle it either way\n"},
		"the same documents": {"", turned, 0, 0, false, "may still get others (95% confidence)\n"},
	} {
		f := files(t, map[string]string{"qrels": q.String() + c.grades, "baseline": base.String(), "candidate": c.cand})
		if code, rep, summary := gateRun(t, f, "-metric", "recall@5"); code != c.code || len(rep.ToJudge) != c.list || (rep.MoreQueries > 0) != c.more || !strings.HasSuffix(summary, c.last) {
			t.Errorf("%s: exit %d, %d to judge, %d more queries, want %d and %q\n%s", name, code, len(rep.ToJudge), rep.MoreQueries, c.code, c.last, summary)
		}
	}
}

// A prompt that takes 3 longer passages in place of 5 loses what stood at place 4. The
// first 3 of both runs do not show it, and the places that the error says to fill do.
func TestFewerPassagesOnPurpose(t *testing.T) {
	q, five := answers(100, 5, at(at(nil, 1, 1, 47), 4, 48, 57))
	var three, filled strings.Builder
	for line := range strings.Lines(five) {
		f := strings.Fields(line)
		if f[3] > "3" {
			fmt.Fprintf(&filled, "%s Q0 empty-%s %s %s t\n", f[0], f[3], f[3], f[4])
			continue
		}
		three.WriteString(line)
		filled.WriteString(line)
	}
	for _, c := range []struct {
		name, cand, metric string
		code               int
		says               string
	}{
		{"as they are", three.String(), "recall@5", 1, "fill each query up to 5 with made-up documents below its own, such as empty-4; -metric recall@3 is right only where both searches use no more than 3,"},
		{"the first three", three.String(), "recall@3", 0, "gate: pass: the top 3 of every query holds the same documents"},
		{"filled", filled.String(), "recall@5", 2, "Recall@5 0.5700 to 0.4700"},
	} {
		if code, _, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": five, "candidate": c.cand}), "-metric", c.metric); code != c.code || !strings.Contains(summary, c.says) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", c.name, code, c.code, c.says, summary)
		}
	}
}

// The Recalls of the first run handed round among the queries add up to another last
// place, in all and in the group. The change is 0 in the report and in every line,
// and a floor of 0 leaves the accepted loss to -max-loss. The share missed is 0 too
// where every query finds all that it has.
func TestAChangeOfZero(t *testing.T) {
	var q, group strings.Builder
	run := func(found ...int) string {
		var r strings.Builder
		for i, n := range found {
			for p := range 3 {
				doc := fmt.Sprintf("d%d", p)
				if p >= n {
					doc = fmt.Sprintf("x%d", p)
				}
				fmt.Fprintf(&r, "q%d Q0 %s %d %d t\n", i, doc, p+1, 9-p)
			}
		}
		return r.String()
	}
	for i := range 6 {
		for p := range 3 {
			fmt.Fprintf(&q, "q%d 0 d%d 1\n", i, p)
		}
		if i%2 == 1 {
			fmt.Fprintf(&group, "q%d\todd\n", i)
		}
	}
	f := files(t, map[string]string{"qrels": q.String(), "groups": group.String(), "baseline": run(1, 3, 2, 3, 0, 1), "candidate": run(0, 3, 2, 1, 1, 3)})
	code, rep, summary := gateRun(t, f, "-baseline", f["candidate"], "-groups", f["groups"], "-metric", "recall@3", "-max-loss", "0")
	if code != 3 {
		t.Fatalf("exit %d\n%s", code, summary)
	}
	for name, v := range map[string]float64{
		"change": rep.Change, "judged_only": rep.JudgedOnly.Change, "rebuild_floor": rep.RebuildFloor.Change, "max_loss": rep.MaxLoss,
		"group": rep.Groups[0].Change, "group's rebuild_floor": rep.Groups[0].RebuildFloor.Change,
	} {
		if v != 0 {
			t.Errorf("%s is %g", name, v)
		}
	}
	if strings.Contains(summary, "-0.0000") || !strings.Contains(summary, "accepted (-max-loss 0)") {
		t.Errorf("the summary:\n%s", summary)
	}

	var all, base, cand strings.Builder
	for i := range 6 {
		fmt.Fprintf(&all, "q%d 0 d 1\n", i)
		fmt.Fprintf(&base, "q%[1]d Q0 d 1 2 t\nq%[1]d Q0 x 2 1 t\n", i)
		fmt.Fprintf(&cand, "q%[1]d Q0 d 1 2 t\nq%[1]d Q0 y 2 1 t\n", i)
	}
	if _, _, summary := gateRun(t, files(t, map[string]string{"qrels": all.String(), "baseline": base.String(), "candidate": cand.String()}), "-metric", "recall@2"); !strings.Contains(summary, "the share missed rise from 0.0000 to 0.0500") {
		t.Errorf("nothing missed:\n%s", summary)
	}
}

// Where Recall@k cannot reach 1 the summary says how high it can, and the share
// missed counts from there.
func TestHighestRecallOfTheQrels(t *testing.T) {
	q, r := answers(80, 5, at(nil, 1, 1, 72))
	q = strings.ReplaceAll(q, "q080 0 d80 1", "q080 0 d80 0") // no relevant document
	for i := range 9 {                                        // 10 of them, of which 5 can be found
		q += fmt.Sprintf("q001 0 more%d 1\n", i)
	}
	for i := range 4 { // 5 of them, which can all be found
		q += fmt.Sprintf("q002 0 more%d 1\n", i)
	}
	code, rep, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": r, "candidate": strings.Replace(r, " x16 ", " other ", 1)}), "-metric", "recall@5")
	// 70 queries find their one, q001 one of ten and q002 one of five: 70.3 of 78.5.
	if code != 0 || math.Abs(rep.Baseline-70.3/80) > 1e-12 ||
		!strings.Contains(summary, "gate: Recall@5 can be at most 0.9812 here: 1 queries have no relevant document in the qrels, and 1 have more than 5\n") ||
		!strings.Contains(summary, "rise from 0.1025 to 0.1464\n") {
		t.Fatalf("exit %d, %v\n%s", code, rep.Baseline, summary)
	}
}

// A new way to cut the documents gives new IDs, and the qrels fit one run alone.
// The gate then says so last, whichever run it is, and does not where two searches
// differ as much on one index, or where both find the answers.
func TestDocumentIDsThatChanged(t *testing.T) {
	q, old := answers(100, 10, at(nil, 2, 1, 90))
	renamed := func(found int) string {
		var b strings.Builder
		for line := range strings.Lines(old) {
			var query int
			var doc, rest string
			if _, err := fmt.Sscanf(line, "q%d Q0 %s %s", &query, &doc, &rest); err != nil {
				t.Fatal(err)
			}
			if !strings.HasPrefix(doc, "d") || query > found {
				line = strings.Replace(line, " Q0 ", " Q0 new-", 1)
			}
			b.WriteString(line)
		}
		return b.String()
	}
	_, weak := answers(100, 10, at(nil, 2, 1, 10))
	// partly has the IDs of old for the right passages of the first found queries and
	// for others, so many that shared of the 1,000 results are of old.
	partly := func(found, shared int) string {
		var b strings.Builder
		others := shared - found
		for line := range strings.Lines(renamed(found)) {
			if others > 0 && strings.Contains(line, " new-x") {
				line, others = strings.Replace(line, " new-", " ", 1), others-1
			}
			b.WriteString(line)
		}
		return b.String()
	}
	const says = "gate hint: one Recall is less than half of the other, and %d%% of the candidate's top 10 are in the baseline's: either one search is far worse, or the document IDs changed, as they do with new chunks, and the qrels fit the %s's alone; https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#judge-a-list-of-questions-with-answers says how to judge answers in place of chunks\n"
	for _, c := range []struct {
		name, base, cand string
		code             int
		says             string
	}{
		{"new IDs", old, renamed(10), 2, fmt.Sprintf(says, 1, "baseline")},
		{"qrels of the new IDs", renamed(10), old, 0, fmt.Sprintf(says, 1, "candidate")},
		{"a third of the results less one", old, partly(44, 333), 2, fmt.Sprintf(says, 33, "baseline")},
		{"a third of the results", old, partly(44, 334), 2, ""},
		{"half of the Recall", old, partly(45, 45), 2, ""},
		{"one index", old, weak, 2, ""},
		{"new IDs, answers judged", old, renamed(90), 0, ""},
	} {
		code, _, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": c.base, "candidate": c.cand}), "-metric", "recall@10")
		lines := strings.Split(summary, "\n")
		verdict := map[int]string{0: "gate: pass: ", 2: "gate: fail: "}[code]
		if code != c.code || !strings.Contains(summary, c.says) || !strings.HasPrefix(lines[len(lines)-2], verdict) || c.says == "" && strings.Contains(summary, "IDs changed") {
			t.Errorf("%s: exit %d, want %d and %q\n%s", c.name, code, c.code, c.says, summary)
		}
	}
}

// Qrels that judge every document of the worse run are of its IDs, so that search is
// worse and no ID changed, as with the qrels that docs/OWN-DATA.md makes.
func TestDocumentIDsThatTheQrelsHold(t *testing.T) {
	q, base := answers(100, 5, at(nil, 1, 1, 90))
	_, other := answers(100, 5, at(nil, 1, 1, 30))
	cand := strings.ReplaceAll(other, " Q0 x", " Q0 y")
	for _, judged := range []bool{false, true} {
		grades := ""
		for line := range strings.Lines(cand) {
			if f := strings.Fields(line); judged && strings.HasPrefix(f[2], "y") {
				grades += f[0] + " 0 " + f[2] + " 0\n"
			}
		}
		code, _, summary := gateRun(t, files(t, map[string]string{"qrels": q + grades, "baseline": base, "candidate": cand}), "-metric", "recall@5")
		if code != 2 || strings.Contains(summary, "the document IDs changed") == judged {
			t.Errorf("judged %v: exit %d\n%s", judged, code, summary)
		}
	}
}

// Where the baseline's top k is judged, a document that nobody judged counts as
// much as the judged ones at its place are found relevant, whatever their grades:
// twenty queries lose a document of a high grade from the first place to an
// unjudged one.
func TestRecallLostToUnjudgedDocuments(t *testing.T) {
	q, base := answers(40, 5, at(nil, 1, 1, 40))
	for line := range strings.Lines(base) {
		if f := strings.Fields(line); strings.HasPrefix(f[2], "x") {
			q += f[0] + " 0 " + f[2] + " 0\n"
		}
	}
	cand := base
	for i := 1; i <= 20; i++ {
		q = strings.Replace(q, fmt.Sprintf(" 0 d%d 1\n", i), fmt.Sprintf(" 0 d%d 100\n", i), 1)
		cand = strings.Replace(cand, fmt.Sprintf(" d%d 1 ", i), " new 1 ", 1)
	}
	code, rep, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": base, "candidate": cand}), "-metric", "recall@5")
	if code != 3 || len(rep.ToJudge) != 20 || !strings.Contains(summary, "the candidate's top 5 lacks 20 of the 40 relevant ones in the baseline's; to_judge in the report lists 20: judge them and gate again\n") {
		t.Fatalf("exit %d, %d to judge\n%s", code, len(rep.ToJudge), summary)
	}
	// A query without results in the candidate's run counts by its judgements alone:
	// six of them, in which the baseline has an unjudged document, are no losses yet.
	more, moreBase, moreCand := q, base, cand
	for i := 41; i <= 46; i++ {
		more += fmt.Sprintf("q%03d 0 d%d 1\n", i, i)
		moreBase += fmt.Sprintf("q%03d Q0 other 1 1 t\n", i)
		moreCand += fmt.Sprintf("q%03d Q0 none 1 0 none\n", i)
	}
	if code, _, summary := gateRun(t, files(t, map[string]string{"qrels": more, "baseline": moreBase, "candidate": moreCand}), "-metric", "recall@5"); code != 3 {
		t.Fatalf("six without results: exit %d\n%s", code, summary)
	}
	// Once they are judged not relevant the candidate fails.
	for i := 1; i <= 20; i++ {
		q += fmt.Sprintf("q%03d 0 new 0\n", i)
	}
	if code, _, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": base, "candidate": cand}), "-metric", "recall@5"); code != 2 {
		t.Fatalf("judged: exit %d\n%s", code, summary)
	}
}
