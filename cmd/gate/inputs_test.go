package main

import (
	"bytes"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// Inputs that teams give wrongly and that got a pass without a word, each by the
// command line (D135 to D138).

// lines writes a file with one line for each document that docs names for query i of
// n, as format has it from the query, the document and its place.
func lines(n int, format string, docs func(i int) string) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		for j, d := range strings.Fields(docs(i)) {
			fmt.Fprintf(&b, format, i, d, j+1)
		}
	}
	return b.String()
}

// same gives every query the same documents.
func same(docs string) func(int) string { return func(int) string { return docs } }

const (
	trecLine = "q%[1]d Q0 %[2]s %[3]d -%[3]d t\n"
	judged1  = "q%[1]d 0 %[2]s 1\n"
	judged0  = "q%[1]d 0 %[2]s 0\n"
)

// The hits of an _msearch stand in the order that the user saw. With sort a later
// one can have a higher score, and with one such query the whole file has the order of
// its hits, with a line in the summary: also the queries whose scores fall or are
// equal, and a file whose scores rise in every query, which is no run of distances.
// Without such a hit the scores order it as before, and equal ones by document ID
// (D135).
func TestOrderOfTheHits(t *testing.T) {
	const n = 12
	// r is relevant and s is not. Each query has the hits that of names, such as "s:1 r:9".
	answer := func(of func(i int) string) string {
		var queries, answers []string
		for i := 1; i <= n; i++ {
			var hits []string
			for _, h := range strings.Fields(of(i)) {
				doc, score, _ := strings.Cut(h, ":")
				hits = append(hits, fmt.Sprintf(`{"_id": %q, "_score": %s, "sort": [7, %[2]s]}`, doc, score))
			}
			queries = append(queries, fmt.Sprintf(`"q%d": "text"`, i))
			answers = append(answers, `{"timed_out": false, "_shards": {"total": 1, "successful": 1}, "hits": {"hits": [`+strings.Join(hits, ", ")+`]}}`)
		}
		return `{"queries": {` + strings.Join(queries, ", ") + `}, "responses": [` + strings.Join(answers, ", ") + "]}"
	}
	one := func(rest string) func(int) string { // the later hit with a higher score in q3 alone
		return func(i int) string { return map[bool]string{true: "s:1 r:9", false: rest}[i == 3] }
	}
	for name, c := range map[string]struct {
		hits      func(int) string
		candidate float64 // the mean nDCG@10 to four decimals
		n         int     // how many queries the line counts, or 0 for no line
	}{
		"sorted by stock":                   {same("s:1 r:9 x:0.5"), 0.6309, n},
		"scores that rise down every query": {same("s:1 x:2 r:9"), 0.5, n},
		"one query, and equal scores":       {one("r:2 s:2"), 0.9692, 1},
		"one query, and falling scores":     {one("s:2 r:1"), 0.6309, 1},
		"equal scores alone":                {same("x:2 r:2 s:1"), 0.6309, 0},
		"equal scores, the relevant first":  {same("r:2 x:2 s:1"), 0.6309, 0},
	} {
		f := files(t, map[string]string{"qrels": lines(n, judged1, same("r")) + lines(n, judged0, same("s x")), "baseline": lines(n, trecLine, same("r s")), "candidate": answer(c.hits)})
		_, rep, summary := gateRun(t, f)
		line := fmt.Sprintf("gate hint: %s: in %d of its 12 queries a hit has a higher score than one before it, as with sort, so every query has the order of its hits\n", f["candidate"], c.n)
		if printed(rep.Candidate) != printed(c.candidate) || (c.n > 0) != strings.Contains(summary, line) || strings.Count(summary, "gate hint: ") != min(c.n, 1) {
			t.Errorf("%s: candidate %.4f, want %.4f and a line for %d queries\n%s", name, rep.Candidate, c.candidate, c.n, summary)
		}
	}
}

// A reranker that writes its rank and leaves the first stage's score gives a run
// whose ranks say another order than its scores, by which the gate would judge the
// first stage. One such query is an error, if its ranks are whole numbers and no two
// are the same (D135). JSON has no ranks.
func TestRanksAgainstTheScores(t *testing.T) {
	// Each query of 4 has the lines that q names: document, rank and score.
	written := func(q func(i int) string) string {
		var b strings.Builder
		for i := 1; i <= 4; i++ {
			for _, l := range strings.Fields(q(i)) {
				f := strings.Split(l, ":")
				fmt.Fprintf(&b, "q%d Q0 %s %s %s t\n", i, f[0], f[1], f[2])
			}
		}
		return b.String()
	}
	first := func(n int, one, rest string) func(int) string {
		return func(i int) string { return map[bool]string{true: one, false: rest}[i <= n] }
	}
	const reranked, agrees = "u1:1:0.8 r:2:0.9 u2:3:0.7", "r:1:0.9 u1:2:0.8 u2:3:0.7"
	const u1 = "u1 at rank 1 with the score 0.8 and r at rank 2 with 0.9"
	for name, c := range map[string]struct {
		q      func(int) string
		counts string // the queries that the error counts, or "" for none
		pair   string // the first of them, with its two documents
	}{
		"every query":                     {same(reranked), "4", "q1 has " + u1},
		"one query":                       {func(i int) string { return map[bool]string{true: reranked, false: agrees}[i == 3] }, "1", "q3 has " + u1},
		"none":                            {same(agrees), "", ""},
		"lines in the order of the score": {same("u1:1:0.9 r:40:0.8 u2:2:0.7"), "4", "q1 has u2 at rank 2 with the score 0.7 and r at rank 40 with 0.8"},
		"ranks from 0":                    {same("u1:0:0.8 r:1:0.9 u2:2:0.7"), "4", "q1 has u1 at rank 0 with the score 0.8 and r at rank 1 with 0.9"},
		"ranks 1.0 and so on":             {same("u1:1.0:0.8 r:2.0:0.9 u2:3.0:0.7"), "4", "q1 has " + u1},
		"one document a query":            {same("r:1:0.9"), "", ""},
		"equal scores":                    {same("u1:1:0.9 r:2:0.9 u2:3:0.7"), "", ""},
		"every rank 0":                    {same("u1:0:0.8 r:0:0.9 u2:0:0.7"), "", ""},
		"a rank twice":                    {first(4, "u1:1:0.8 r:2:0.9 u2:2:0.7", ""), "", ""},
		"a rank twice in one query":       {first(1, "u1:1:0.8 r:2:0.9 u2:2:0.7", reranked), "3", "q2 has " + u1},
		"a rank no whole number":          {first(4, "u1:1:0.8 r:1.5:0.9 u2:2:0.7", ""), "", ""},
	} {
		contents := map[string]string{"qrels": lines(4, judged1, same("r")) + lines(4, judged0, same("u1 u2")), "baseline": written(same(agrees)), "candidate": written(c.q)}
		f := files(t, contents)
		var stdout, stderr bytes.Buffer
		code := gate([]string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"]}, &stdout, &stderr)
		want := fmt.Sprintf("gate: %s: in %s of its 4 queries a document has a higher score than one at an earlier rank: query %s; %s\n", f["candidate"], c.counts, c.pair, ways)
		if c.counts == "" && code == 1 || c.counts != "" && (code != 1 || stderr.String() != want) {
			t.Errorf("%s: exit %d, stderr %q, want %q", name, code, stderr.String(), want)
		}
		// An object has no order, so neither its own nor these ranks are one.
		if text := asJSON(contents["candidate"]); text != "" {
			f["candidate"] = files(t, map[string]string{"run": text})["run"]
			if code, _, summary := gateRun(t, f); code == 1 {
				t.Errorf("%s, in JSON: exit %d\n%s", name, code, summary)
			}
		}
	}
}

// A reranker that turns the first search's order round in most queries gives scores
// that rise with its ranks, as distances do, and else some of them contradict. To who
// reranks, the first search's scores seem right too. Both errors name minus the rank as
// the score first, which judges what users see and fails the worse candidate. The other
// way, 0 as the rank and the documents listed by their scores, reads as well, and passes
// it, since it judges the first search (D135).
func TestWaysOutOfRanksAgainstScores(t *testing.T) {
	for name, scores := range map[string][]string{"turned round": {"new:7", "u:8", "r:9"}, "in part": {"u:8", "r:9", "new:7"}} {
		written := func(line func(place int, doc, score string) string, order []string) string {
			var b strings.Builder
			for i := 1; i <= 20; i++ {
				for j, h := range order {
					doc, score, _ := strings.Cut(h, ":")
					fmt.Fprintf(&b, "q%d Q0 %s t\n", i, line(j+1, doc, score))
				}
			}
			return b.String()
		}
		f := files(t, map[string]string{"qrels": lines(20, judged1, same("r")) + lines(20, judged0, same("u new")), "baseline": lines(20, trecLine, same("r u")),
			"as it is": written(func(place int, doc, score string) string { return fmt.Sprintf("%s %d %s", doc, place, score) }, scores),
			"the rank": written(func(place int, doc, _ string) string { return fmt.Sprintf("%s %d -%[2]d", doc, place) }, scores),
			"0":        written(func(_ int, doc, score string) string { return fmt.Sprintf("%s 0 %s", doc, score) }, []string{"r:9", "u:8", "new:7"})})
		for way, want := range map[string]int{"as it is": 1, "the rank": 2, "0": 0} {
			var stdout, stderr bytes.Buffer
			code := gate([]string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f[way]}, &stdout, &stderr)
			if code != want || code == 1 && !strings.HasSuffix(stderr.String(), "; "+ways+"\n") {
				t.Errorf("%s, %s: exit %d, want %d\n%s", name, way, code, want, stderr.String())
			}
		}
	}
}

// A pass where the candidate's results were judged and a baseline's were not may
// come from the baseline's good documents that nobody judged, as good is here. It is
// "cannot tell", with these to judge, where the qrels have a grade of 0 or below, at
// most a fifth of the candidate's top k is unjudged and more than a fifth of a
// baseline's, one of a rebuild too. Once they are judged the same command fails the
// candidate, or passes it (D136).
func TestJudgedOnTheCandidatesSideAlone(t *testing.T) {
	const n = 20
	const zero = "bad b2 b3 b4 b5"
	for name, c := range map[string]struct {
		baseline, candidate, rebuild, zero string
		code, list                         int
		who, shares                        string
	}{
		"the candidate's alone":         {"good known", "known bad", "", zero, 3, n, "baseline", "0.5000 0.0000"},
		"two of five unjudged":          {"good known n2 b2 b3", "known bad b2 b3 b4", "", zero, 3, 2 * n, "baseline", "0.4000 0.0000"},
		"one of five unjudged":          {"b2 known b3 b4 good", "known bad b2 b3 b4", "", zero, 0, 0, "", ""},
		"one of five of the candidate":  {"good known n2 b2 b3", "known bad b2 b3 new", "", zero, 3, 2 * n, "baseline", "0.4000 0.2000"},
		"two of five of the candidate":  {"good known n2 b2 b3", "known n4 new bad b2", "", zero, 0, 0, "", ""},
		"relevant documents alone":      {"good known", "known", "", "", 0, 0, "", ""},
		"a worse candidate by any look": {"good known", "bad b2 b3 known", "", zero, 2, 0, "", ""},
		"a rebuild's alone":             {"known bad", "known bad", "good known", zero, 3, n, "rebuild", "0.5000 0.0000"},
	} {
		f := files(t, map[string]string{"qrels": lines(n, judged1, same("known")) + lines(n, judged0, same(c.zero)),
			"baseline": lines(n, trecLine, same(c.baseline)), "candidate": lines(n, trecLine, same(c.candidate)), "rebuild": lines(n, trecLine, same(c.rebuild))})
		var extra []string
		if c.rebuild != "" {
			extra = []string{"-baseline", f["rebuild"]}
		}
		code, rep, summary := gateRun(t, f, extra...)
		want := ""
		if c.code == 3 {
			shares := strings.Fields(c.shares)
			want = fmt.Sprintf("gate: cannot tell: the pass may come from documents that nobody has judged and that count as not relevant: %s of the top 10 in %s, and %s in the candidate's; judge all %d that to_judge in the report lists, then gate again\n", shares[0], f[c.who], shares[1], c.list)
		}
		if code != c.code || rep.Pass != (code == 0) || len(rep.ToJudge) != c.list || !strings.HasSuffix(summary, want) {
			t.Errorf("%s: exit %d, %d to judge, want %d, %d and %q\n%s", name, code, len(rep.ToJudge), c.code, c.list, want, summary)
			continue
		}
		if c.list == 0 {
			continue
		}
		place := unseen{"q1", "", "good", 1, 0}
		if c.rebuild != "" {
			place.Baseline = 0
		}
		if rep.ToJudge[0] != place || slices.ContainsFunc(rep.ToJudge, func(u unseen) bool { return u.Document == "new" }) {
			t.Errorf("%s: to judge %+v, want %+v first and none of the candidate's alone", name, rep.ToJudge, place)
		}
		for grade, want := range map[int]int{1: 2, 0: 0} {
			if c.rebuild != "" { // what the candidate loses against the serving run is nothing
				want = 0
			}
			judged := lines(n, judged1, same("known")) + lines(n, judged0, same(c.zero))
			for _, u := range rep.ToJudge {
				judged += fmt.Sprintf("%s 0 %s %d\n", u.QID, u.Document, grade)
			}
			g := files(t, map[string]string{"qrels": judged})
			g["baseline"], g["candidate"] = f["baseline"], f["candidate"]
			if code, _, summary := gateRun(t, g, extra...); code != want {
				t.Errorf("%s, the list judged %d: exit %d, want %d\n%s", name, grade, code, want, summary)
			}
		}
	}
}

// Of a flag given twice the last value alone would count, and a query that the first
// file of -must names would be lost without a word. -baseline is the one that may
// come again (D137). An error in the flags is the last line that the gate prints,
// which the workflow of docs/GATE.md shows, and has no usage after it.
func TestFlagsGivenTwice(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(20, first), "candidate": run(20, except(1, 0)), "a": "q1\n", "b": "q2\n"})
	all := []string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"]}
	twice := func(name string) string {
		return "gate: -" + name + " is given twice, and the last one alone would count; give it once\n"
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-must", f["a"], "-must", f["b"]}, twice("must")},
		{[]string{"--must=" + f["a"], "-must", f["b"]}, twice("must")},
		{[]string{"-must", f["a"], "-k", "5", "-must=" + f["b"]}, twice("must")},
		{[]string{"-qrels", f["qrels"]}, twice("qrels")},
		{[]string{"-candidate", f["candidate"]}, twice("candidate")},
		{[]string{"-groups", "a", "-groups", "b"}, twice("groups")},
		{[]string{"-queries", "a", "-queries", "b"}, twice("queries")},
		{[]string{"-out", "a", "-out", "b"}, twice("out")},
		{[]string{"-k", "5", "-k", "5"}, twice("k")},
		{[]string{"-k=5", "--k", "5"}, twice("k")},
		{[]string{"-worst", "5", "-worst", "6"}, twice("worst")},
		{[]string{"-drop", "0.5", "-drop", "0.4"}, twice("drop")},
		{[]string{"-max-drops", "1", "-max-drops", "0"}, twice("max-drops")},
		{[]string{"-max-loss", "3%", "-max-loss", "1"}, twice("max-loss")},
		{[]string{"-min-change", "0", "-min-change", "-0.1"}, twice("min-change")},
		{[]string{"-version", "-version"}, twice("version")},
		{[]string{"-k", "ten"}, "gate: invalid value \"ten\" for flag -k: parse error\n"},
		{[]string{"-max-loss", "a lot"}, "gate: invalid value \"a lot\" for flag -max-loss: want a loss in the mean nDCG@k from 0 to 1, such as 0.02, or a share of the baseline's mean, such as 3%\n"},
		{[]string{"-recall", "20"}, "gate: flag provided but not defined: -recall\n"},
		{[]string{"-out"}, "gate: flag needs an argument: -out\n"},
	} {
		var stdout, stderr bytes.Buffer
		if code := gate(append(slices.Clone(all), c.args...), &stdout, &stderr); code != 1 || stderr.String() != c.want || stdout.Len() != 0 {
			t.Errorf("%v: exit %d, stderr %q, want %q", c.args, code, stderr.String(), c.want)
		}
	}
	// A value may look like a flag, and a baseline may come again.
	t.Chdir(t.TempDir())
	var stdout, stderr bytes.Buffer
	if code := gate(append(slices.Clone(all), "-baseline", f["baseline"], "-out", "-k", "-k", "5", "-must", f["a"]), &stdout, &stderr); code != 2 || !strings.Contains(stderr.String(), "nDCG@5 ") {
		t.Errorf("a file named -k: exit %d\n%s", code, stderr.String())
	}
}

// Query IDs counted from 0 in the runs and from 1 in the qrels give both runs a mean
// of 0, where the qrels judge some document for every query. There is nothing to
// compare, and the last line shows an ID of each side (D137).
func TestNoRelevantDocumentOnEitherSide(t *testing.T) {
	for name, c := range map[string]struct{ n, offset, code int }{"from 0 and from 1": {20, 1, 3}, "5 queries": {5, 1, 3}, "the same IDs": {20, 0, 0}} {
		of := func(i int) string { return fmt.Sprintf("d%d", i) }
		both := lines(c.n, fmt.Sprintf("%%[1]d Q0 %%[2]s %%[3]d -%%[3]d t\n"), func(i int) string { return of(i+c.offset) + " common" })
		f := files(t, map[string]string{"qrels": lines(c.n, "%[1]d 0 %[2]s 1\n", of) + lines(c.n, "%[1]d 0 %[2]s 0\n", same("common")), "baseline": "0 Q0 d1 1 2 t\n" + both, "candidate": "0 Q0 d1 1 2 t\n" + both})
		code, rep, summary := gateRun(t, f)
		last := fmt.Sprintf("gate: cannot tell: neither run has a relevant document in its top 10, so there is nothing to compare; the IDs of the runs and of the qrels may not be the same ones: %s has query 1 with document common, and %s query 0 with document d1\n", f["qrels"], f["baseline"])
		if code != c.code || rep.Pass != (code == 0) || strings.HasSuffix(summary, last) != (code == 3) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", name, code, c.code, last, summary)
		}
	}
}

// Grades from 1 up without a 0 make every judged document relevant, and -max-loss 1
// accepts the whole scale where 1% was meant. Both leave a line in the summary, which
// a workflow finds by its start, and the verdict as it is (D138).
func TestHints(t *testing.T) {
	const n = 20
	grades := func(r, u1, u2 int) string {
		return lines(n, "q%[1]d 0 %[2]s "+fmt.Sprint(r)+"\n", same("r")) + lines(n, "q%[1]d 0 %[2]s "+fmt.Sprint(u1)+"\n", same("u1")) + lines(n, "q%[1]d 0 %[2]s "+fmt.Sprint(u2)+"\n", same("u2 u3 u4"))
	}
	const ungraded = "QRELS has no grade of 0 or below, so every judged document counts as relevant: right if you listed useful documents alone; if your lowest grade means useless, write 0 for it"
	const loss = "-max-loss %s accepts a loss of %s where the baseline's mean is %s, so every candidate passes by its mean; one percent is written 1%%"
	five := "r u1 u2 u3 u4"
	for name, c := range map[string]struct {
		qrels, baseline, loss, want string
	}{
		"1 to 5":                         {grades(5, 2, 1), five, "", ungraded},
		"1 to 5, a fifth unjudged":       {grades(5, 2, 1), "r u1 u2 u3 new", "", ungraded},
		"1 to 5, more than that":         {grades(5, 2, 1), "r u1 u2 new other", "", ""},
		"with a 0":                       {grades(5, 2, 0), five, "", ""},
		"with a grade below 0":           {grades(5, 2, -1), five, "", ""},
		"1 alone":                        {grades(1, 1, 1), five, "", ""},
		"-max-loss 1":                    {grades(1, 0, 0), five, "1", fmt.Sprintf(loss, "1", "1.0000", "1.0000")},
		"-max-loss 100%":                 {grades(1, 0, 0), "u1 r", "100%", fmt.Sprintf(loss, "100%", "0.6309", "0.6309")},
		"-max-loss as large as the mean": {grades(1, 0, 0), "u1 u2 r", "0.5", fmt.Sprintf(loss, "0.5", "0.5000", "0.5000")},
		"-max-loss below the mean":       {grades(1, 0, 0), "u1 r", "0.5", ""},
		"-max-loss 1%":                   {grades(1, 0, 0), five, "1%", ""},
		"a baseline that finds nothing":  {grades(1, 0, 0), "u1 u2", "0.02", ""},
	} {
		f := files(t, map[string]string{"qrels": c.qrels, "baseline": lines(n, trecLine, same(c.baseline)), "candidate": lines(n, trecLine, same("r"))})
		var extra []string
		if c.loss != "" {
			extra = []string{"-max-loss", c.loss}
		}
		code, _, summary := gateRun(t, f, extra...)
		if c.want != "" {
			c.want = "gate hint: " + strings.Replace(c.want, "QRELS", f["qrels"], 1) + "\n"
		}
		if code == 1 || !strings.Contains(summary, c.want) || strings.Count(summary, "gate hint: ") != min(len(c.want), 1) {
			t.Errorf("%s: exit %d, want %q\n%s", name, code, c.want, summary)
		}
	}
}

// Recall is judged on the same files, so what holds for nDCG above holds for it. The
// one difference is a candidate with the serving run's documents in every top k, which
// passes whatever a rebuild found that nobody has judged, since no judgement changes it
// (D139).
func TestInputsWithRecall(t *testing.T) {
	const n = 100
	judged := lines(n, judged1, same("known")) + lines(n, judged0, same("bad b2"))
	var queries, answers []string
	for i := 1; i <= n; i++ {
		queries = append(queries, fmt.Sprintf(`"q%d": "text"`, i))
		answers = append(answers, `{"timed_out": false, "_shards": {"total": 1, "successful": 1}, "hits": {"hits": [{"_id": "bad", "_score": 1}, {"_id": "known", "_score": 2}]}}`)
	}
	sorted := `{"queries": {` + strings.Join(queries, ", ") + `}, "responses": [` + strings.Join(answers, ", ") + "]}"
	trec := func(docs string) string { return lines(n, trecLine, same(docs)) }
	for name, c := range map[string]struct {
		qrels, baseline, candidate, rebuild string
		args                                string
		code                                int
		says                                string
	}{
		"a sorted _msearch":              {judged, trec("known"), sorted, "", "recall@1", 2, "gate hint: CAND: in 100 of its 100 queries a hit has a higher score than one before it, as with sort, "},
		"ranks against the scores":       {judged, trec("known bad"), "q1 Q0 bad 1 1 t\nq1 Q0 known 2 2 t\nq1 Q0 b2 3 0 t\n", "", "recall@2", 1, "gate: CAND: in 1 of its 1 queries a document has a higher score than one at an earlier rank: query q1 has bad "},
		"the candidate's results judged": {judged, trec("good known"), trec("known bad"), "", "recall@2", 3, "gate: cannot tell: the pass may come from documents that nobody has judged and that count as not relevant: 0.5000 of the top 2 in BASE, and 0.0000 in the candidate's; judge all 100 that "},
		"a rebuild's not judged":         {judged, trec("known bad"), trec("known b2"), trec("known good"), "recall@2", 3, "0.5000 of the top 2 in REBUILD, and "},
		"and the same documents":         {judged, trec("known bad"), trec("bad known"), trec("known good"), "recall@2", 0, "gate: pass: the top 2 of every query holds the same documents in both runs; "},
		"no relevant document":           {judged, trec("bad b2"), trec("bad b2"), "", "recall@2", 3, "gate: cannot tell: neither run has a relevant document in its top 2, so there is nothing to compare; "},
		"grades without a 0":             {strings.ReplaceAll(strings.ReplaceAll(judged, " 1\n", " 5\n"), " 0\n", " 1\n"), trec("known bad"), trec("known bad"), "", "recall@2", 0, "gate hint: QRELS has no grade of 0 or below, "},
		"-max-loss 1":                    {judged, trec("known bad"), trec("bad b2"), "", "recall@2 -max-loss 1", 2, "gate hint: -max-loss 1 accepts a loss of 1.0000 where the baseline's mean is 1.0000, "},
		"-metric twice":                  {judged, trec("known bad"), trec("known bad"), "", "recall@2 -metric recall@1", 1, "gate: -metric is given twice, and the last one alone would count; give it once; judge.py of docs/OWN-DATA.md gives it itself\n"},
	} {
		f := files(t, map[string]string{"qrels": c.qrels, "baseline": c.baseline, "candidate": c.candidate, "rebuild": c.rebuild})
		args := append([]string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"], "-metric"}, strings.Fields(c.args)...)
		if c.rebuild != "" {
			args = append(args, "-baseline", f["rebuild"])
		}
		var stdout, stderr bytes.Buffer
		code := gate(args, &stdout, &stderr)
		want := strings.NewReplacer("QRELS", f["qrels"], "BASE", f["baseline"], "CAND", f["candidate"], "REBUILD", f["rebuild"]).Replace(c.says)
		if code != c.code || !strings.Contains(stderr.String(), want) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", name, code, c.code, want, stderr.String())
		}
	}
}

// A team that judges the first documents of the new search alone, to a depth below k, has
// judged too few of its top k for the rule at that depth. The first 3, 5 or 10
// documents show it too. Both runs have b first. The serving run has the relevant a at place 15 and
// the candidate does not, so that the candidate fails with every document judged. Each
// depth is the only one to show one of the cases (D139).
func TestJudgedToADepthBelowK(t *testing.T) {
	const n = 100
	place := func(run string, i int) string {
		switch {
		case i == 1:
			return "b"
		case i == 15 && run == "s":
			return "a"
		}
		return fmt.Sprintf("%s%d", run, i)
	}
	docs := func(run string, from, to int) string {
		var out []string
		for i := from; i <= to; i++ {
			out = append(out, place(run, i))
		}
		return strings.Join(out, " ")
	}
	for _, c := range []struct {
		k, candidate, baseline int    // the depth of the gate, and how many documents of each run are judged
		shares                 string // the depth that shows it, and the two unjudged shares there
		code                   int
	}{
		{20, 3, 1, "3 0.6667 0.0000", 3}, {20, 5, 3, "5 0.4000 0.0000", 3}, {20, 10, 5, "10 0.5000 0.0000", 3}, {20, 20, 10, "20 0.5000 0.0000", 3},
		{20, 3, 3, "", 0}, {20, 10, 10, "", 0}, {20, 20, 20, "", 2},
		{10, 3, 1, "3 0.6667 0.0000", 3}, {10, 5, 3, "5 0.4000 0.0000", 3}, {10, 10, 5, "10 0.5000 0.0000", 3}, {10, 5, 5, "", 0}, {10, 10, 10, "", 0},
		{5, 3, 1, "3 0.6667 0.0000", 3}, {5, 5, 3, "5 0.4000 0.0000", 3}, {3, 3, 1, "3 0.6667 0.0000", 3},
		{20, 2, 1, "", 0}, // the first 2 alone show at no depth, which is a limit
	} {
		judged := lines(n, judged1, same("b")) + lines(n, judged0, same(docs("c", 2, c.candidate))) + lines(n, judged0, same(strings.Replace(docs("s", 2, c.baseline), " a ", " ", 1)))
		if c.baseline >= 15 {
			judged += lines(n, judged1, same("a"))
		}
		f := files(t, map[string]string{"qrels": judged, "baseline": lines(n, trecLine, same(docs("s", 1, 20))), "candidate": lines(n, trecLine, same(docs("c", 1, 20)))})
		for _, flags := range [][]string{{"-k", fmt.Sprint(c.k)}, {"-metric", fmt.Sprintf("recall@%d", c.k)}} {
			code, rep, summary := gateRun(t, f, flags...)
			last, list := "", 0
			if s := strings.Fields(c.shares); len(s) > 0 {
				list = (c.k - c.baseline) * n
				last = fmt.Sprintf("gate: cannot tell: the pass may come from documents that nobody has judged and that count as not relevant: %s of the top %s in %s, and %s in the candidate's; judge all %d that to_judge in the report lists, then gate again\n", s[1], s[0], f["baseline"], s[2], list)
			}
			if code != c.code || !strings.HasSuffix(summary, last) || code == 3 && len(rep.ToJudge) != list {
				t.Errorf("%v, %d and %d judged: exit %d, want %d and %q, %d to judge\n%s", flags, c.candidate, c.baseline, code, c.code, last, len(rep.ToJudge), summary)
			}
		}
	}
}

// The last line of the summary is the verdict's, whatever else there is to say. Here
// everything is said at once that can be beside a "cannot tell" (D139).
func TestTheVerdictStandsLast(t *testing.T) {
	const n = 40
	var queries, answers []string
	for i := 0; i <= n; i++ { // q0 is not in the qrels, and q40 has no answer
		queries = append(queries, fmt.Sprintf(`"q%d": "text"`, i))
		hits := `{"_id": "c2", "_score": 1}, {"_id": "c1", "_score": 2}`
		if i%3 == 0 {
			hits += `, {"_id": "c3", "_score": 1}`
		}
		if i == n {
			hits = ""
		}
		answers = append(answers, `{"timed_out": false, "_shards": {"total": 1, "successful": 1}, "hits": {"hits": [`+hits+`]}}`)
	}
	f := files(t, map[string]string{"qrels": lines(n, judged1, same("c1")) + lines(n, judged0, same("c2 c3")),
		"baseline":  lines(n, trecLine, func(i int) string { return map[bool]string{true: "c1 s2 s3", false: "s1 s2 s3"}[i > n-8] }),
		"candidate": `{"queries": {` + strings.Join(queries, ", ") + `}, "responses": [` + strings.Join(answers, ", ") + "]}"})
	_, _, summary := gateRun(t, f, "-metric", "recall@3", "-max-loss", "1")
	said := strings.Split(strings.TrimSuffix(summary, "\n"), "\n")
	for _, note := range []string{"gate hint: " + f["candidate"] + ": in 40 of its 41 queries a hit has ", "gate hint: -max-loss 1 accepts ", "gate hint: one Recall is less than half of the other, ", "queries without a result in the candidate run", "are not in the qrels", "queries with fewer than 3 results", "worst queries: "} {
		if !strings.Contains(strings.Join(said[:len(said)-1], "\n"), note) {
			t.Errorf("before the last line nothing says %q", note)
		}
	}
	if !strings.HasPrefix(said[len(said)-1], "gate: cannot tell: the pass may come from documents that nobody has judged ") {
		t.Errorf("the last line is %q", said[len(said)-1])
	}
	if t.Failed() {
		t.Log(summary)
	}
}

// Queries for which a run has no result have nothing to judge, so they are not in the
// shares of the rule, though the summary counts them as unjudged. Here the serving run
// finds nothing for 8 of 40 queries, which would move its share over the line with one
// document of five unjudged for the others. A run without any result counts as wholly
// unjudged (D139).
func TestSharesWithoutQueriesThatFoundNothing(t *testing.T) {
	const n = 40
	some := func(docs string) func(int) string {
		return func(i int) string { return map[bool]string{true: "none", false: docs}[i <= 8] }
	}
	judged := lines(n, judged1, same("b")) + lines(n, judged0, same("s2 s3 s4 c2 c3 c4 c5"))
	f := files(t, map[string]string{"qrels": judged, "candidate": lines(n, trecLine, same("b c2 c3 c4 c5")),
		"under": lines(n, trecLine, some("b s2 s3 s4 new")), "over": lines(n, trecLine, some("b s2 s3 new other"))})
	for name, want := range map[string]int{"under": 0, "over": 3} {
		f["baseline"] = f[name]
		code, rep, summary := gateRun(t, f)
		if code != want || rep.Unjudged.Baseline <= mostUnjudged || code == 3 && !strings.Contains(summary, "0.4000 of the top 10 in "+f[name]+", and 0.0000 in the candidate's; judge all 64 ") {
			t.Errorf("%s: exit %d, want %d, unjudged %.4f\n%s", name, code, want, rep.Unjudged.Baseline, summary)
		}
	}
	empty := scored{own: eval.Run{"q1": nil}}.first(10, []string{"q1", "q2"}, eval.Qrels{"q1": {"b": 1}, "q2": {"b": 1}}, eval.Qrels{"q1": {"b": 1}, "q2": {"b": 1}}, defaults())
	if !slices.Equal(empty.shares, []float64{1, 1, 1}) || empty.unjudged != 1 {
		t.Errorf("without a result: shares %v, unjudged %v, want 1", empty.shares, empty.unjudged)
	}
}
