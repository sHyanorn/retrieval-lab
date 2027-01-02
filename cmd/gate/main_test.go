package main

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode/utf16"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// files writes each named content to a file in a temporary directory and
// returns the paths by name.
func files(t *testing.T, contents map[string]string) map[string]string {
	t.Helper()
	dir := t.TempDir()
	paths := map[string]string{}
	for name, c := range contents {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(c), 0o644); err != nil {
			t.Fatal(err)
		}
		paths[name] = p
	}
	return paths
}

// qrels judges one relevant document, r<i>, for each of n queries q<i>, and the
// documents u1 to u12 that run ranks above it, which are not.
func qrels(n int) string {
	b := strings.Builder{}
	for i := 1; i <= n; i++ {
		for j := 1; j <= 12; j++ {
			fmt.Fprintf(&b, "q%d 0 u%d 0\n", i, j)
		}
	}
	return relevantAlone(n) + b.String()
}

// relevantAlone judges the one relevant document of each query and no other.
func relevantAlone(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "q%d 0 r%d 1\n", i, i)
	}
	return b.String()
}

// run ranks each query's relevant document at the rank rank gives it, below
// rank-1 other documents; a query whose rank is 0 is left out.
func run(n int, rank func(i int) int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		r := rank(i)
		if r == 0 {
			continue
		}
		for j := 1; j < r; j++ {
			fmt.Fprintf(&b, "q%d Q0 u%d %d %d t\n", i, j, j, 100-j)
		}
		fmt.Fprintf(&b, "q%d Q0 r%d %d %d t\n", i, i, r, 100-r)
	}
	return b.String()
}

func first(int) int { return 1 }

// except ranks query q's relevant document at rank r and every other
// query's first.
func except(q, r int) func(int) int {
	return func(i int) int {
		if i == q {
			return r
		}
		return 1
	}
}

// asJSON writes the TREC run or qrels file text as JSON, the documents of a
// query in the order of their ranks, with a name twice where text lists a
// document twice. It returns "" for a file with a line that is neither's and for
// a run with a rank that is no integer or that two documents of a query share,
// which JSON has no place for.
func asJSON(text string) string {
	quote := func(s string) string {
		b, err := json.Marshal(s)
		if err != nil {
			panic(err) // a string always has a JSON form
		}
		return string(b)
	}
	type entry struct {
		rank int
		text string
	}
	var qids []string
	docs := map[string][]entry{}
	for line := range strings.Lines(text) {
		if strings.Contains(line, "\x00") { // UTF-16
			return ""
		}
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		if len(f) != 4 && len(f) != 6 {
			return ""
		}
		qid, value, rank := f[0], f[3], len(docs[f[0]])
		if len(f) == 6 {
			var err error
			if rank, err = strconv.Atoi(f[3]); err != nil || slices.ContainsFunc(docs[qid], func(e entry) bool { return e.rank == rank }) {
				return ""
			}
			value = f[4]
		}
		if !json.Valid([]byte(value)) {
			value = quote(value)
		}
		if docs[qid] == nil {
			qids = append(qids, qid)
		}
		docs[qid] = append(docs[qid], entry{rank, quote(f[2]) + ": " + value})
	}
	var queries []string
	for _, qid := range qids {
		slices.SortFunc(docs[qid], func(a, b entry) int { return a.rank - b.rank })
		var of []string
		for _, e := range docs[qid] {
			of = append(of, e.text)
		}
		queries = append(queries, quote(qid)+": {"+strings.Join(of, ", ")+"}")
	}
	return "{" + strings.Join(queries, ",\n") + "}\n"
}

// inJSON runs the command as gateRun does, on the qrels and runs among args
// written as JSON, and holds it to what it gave on the TREC files: the exit
// status, the report and the summary or error. Only the error of a line, which
// JSON does not have, may be another.
func inJSON(t *testing.T, args []string, code int, report, summary string) {
	t.Helper()
	args = slices.Clone(args)
	var paths []string
	for i, a := range args {
		if i > 0 && slices.Contains([]string{"-qrels", "-baseline", "-candidate"}, args[i-1]) {
			b, err := os.ReadFile(a)
			text := asJSON(string(b))
			if err != nil || text == "" {
				return
			}
			args[i] = a + ".json"
			if err := os.WriteFile(args[i], []byte(text), 0o644); err != nil {
				t.Fatal(err)
			}
			// The report has the backslashes of a Windows path twice.
			paths = append(paths, args[i], a, strings.ReplaceAll(args[i], `\`, `\\`), strings.ReplaceAll(a, `\`, `\\`))
		}
	}
	var stdout, stderr bytes.Buffer
	got := gate(args, &stdout, &stderr)
	same := strings.NewReplacer(paths...)
	if got != code || same.Replace(stdout.String()) != report || same.Replace(stderr.String()) != summary && !regexp.MustCompile(`: (run|qrels) line \d+: `).MatchString(summary) {
		t.Errorf("in JSON: exit %d\n%s%swant exit %d\n%s%s", got, stderr.String(), stdout.String(), code, summary, report)
	}
}

// gateRun runs the command on the files with the extra flags and returns its
// exit status, its report and its summary. The same files in JSON have to give
// the same.
func gateRun(t *testing.T, f map[string]string, extra ...string) (int, report, string) {
	t.Helper()
	args := append([]string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"]}, extra...)
	var stdout, stderr bytes.Buffer
	code := gate(args, &stdout, &stderr)
	inJSON(t, args, code, stdout.String(), stderr.String())
	var rep report
	if code != 1 {
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("report: %v\n%s", err, stdout.String())
		}
	}
	return code, rep, stderr.String()
}

func TestPassWhenNothingIsLost(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(6), "baseline": run(6, first), "candidate": run(6, first)})
	code, rep, summary := gateRun(t, f)
	if code != 0 || !rep.Pass || rep.Verdict != pass || rep.MoreQueries != 0 || len(rep.Failures) != 0 {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	if rep.Queries != 6 || rep.Equal != 6 || rep.Change != 0 || rep.Interval != [2]float64{0, 0} {
		t.Fatalf("got %+v", rep.summary)
	}
	if want := "gate: pass: the average search changed by +0.0000, the 95% interval reaches down to +0.0000, and a loss of at most 0.0500 is accepted (5% of 1.0000, the default of -max-loss); the top 10 of every query holds the same documents in both runs; with 6 judged queries, up to 39.3% of all queries may still get others (95% confidence)\n"; !strings.HasSuffix(summary, want) {
		t.Fatalf("summary:\n%s", summary)
	}
}

func TestFailWhenAMustQueryLosesItsRelevantDocuments(t *testing.T) {
	// q1's relevant document falls to rank 11, out of the top 10, below u1,
	// which the qrels judge not relevant.
	cand := run(4, except(1, 11))
	f := files(t, map[string]string{"qrels": relevantAlone(4) + "q1 0 u1 0\n", "baseline": run(4, first), "candidate": cand, "must": "q2\nq1\n"})
	code, rep, _ := gateRun(t, f, "-must", f["must"], "-max-drops", "10", "-max-loss", "1")
	if code != 2 || rep.Pass || len(rep.MustLost) != 1 || rep.MustLost[0] != "q1" || len(rep.Failures) != 1 {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	// At -k 20 the document is still in the top k.
	if code, rep, _ := gateRun(t, f, "-must", f["must"], "-k", "20", "-max-drops", "10", "-max-loss", "1"); code != 3 || len(rep.MustLost) != 0 {
		t.Fatalf("-k 20: exit %d, report %+v", code, rep)
	}
}

// A -must query with no relevant document in the baseline's top k has
// nothing to lose, so the candidate does not fail on it (D066): q1's relevant
// document is at rank 11 in both runs.
func TestMustQueryWithNothingToLose(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, except(1, 11)), "candidate": run(4, except(1, 11)), "must": "q1\n"})
	if code, rep, summary := gateRun(t, f, "-must", f["must"]); code != 3 || len(rep.MustLost) != 0 {
		t.Fatalf("exit %d, must_lost %v\n%s", code, rep.MustLost, summary)
	}
}

// The gate ranks a run by score, as trec_eval does, whatever the order of
// its lines: a candidate whose lines are the baseline's in reverse order
// equals it, in nDCG@10 and in the unjudged share. Each query ranks its
// relevant document first, nine judged not relevant next and ten unjudged
// below them.
func TestRunsRankedByScoreNotLineOrder(t *testing.T) {
	var q, lines strings.Builder
	for i := 1; i <= 4; i++ {
		fmt.Fprintf(&q, "q%d 0 r%d 1\n", i, i)
		fmt.Fprintf(&lines, "q%d Q0 r%d 1 100 t\n", i, i)
		for r := 2; r <= 20; r++ {
			doc := fmt.Sprintf("u%d", r)
			if r <= 10 {
				doc = fmt.Sprintf("n%d", r)
				fmt.Fprintf(&q, "q%d 0 %s 0\n", i, doc)
			}
			fmt.Fprintf(&lines, "q%d Q0 %s %d %d t\n", i, doc, r, 101-r)
		}
	}
	reversed := strings.Split(strings.TrimSuffix(lines.String(), "\n"), "\n")
	slices.Reverse(reversed)
	f := files(t, map[string]string{"qrels": q.String(), "baseline": lines.String(), "candidate": strings.Join(reversed, "\n") + "\n"})
	code, rep, summary := gateRun(t, f)
	if code != 3 || rep.Equal != 4 || rep.Baseline != 1 || rep.Candidate != 1 || rep.Unjudged != (unjudged{0, 0}) {
		t.Fatalf("exit %d, report %+v\n%s", code, rep, summary)
	}
}

// With runs of rebuilds, the baseline's unjudged share is the serving run's:
// 0, where the rebuild ranks two unjudged documents above q1's relevant one.
func TestUnjudgedShareOfTheServingRun(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, first), "rebuild": run(4, except(1, 3)), "candidate": run(4, first)})
	if code, rep, summary := gateRun(t, f, "-baseline", f["rebuild"]); code != 3 || rep.Unjudged != (unjudged{0, 0}) {
		t.Fatalf("exit %d, unjudged %+v\n%s", code, rep.Unjudged, summary)
	}
}

func TestFailOnTooManyLargeDrops(t *testing.T) {
	// q1's relevant document falls from rank 1 to rank 3: nDCG@10 from 1 to
	// 1/log2(4) = 0.5, a drop of exactly 0.5.
	cand := run(4, except(1, 3))
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, first), "candidate": cand})
	code, rep, summary := gateRun(t, f, "-max-loss", "1", "-max-drops", "0")
	if code != 2 || rep.WorseByDrop != 1 || rep.MaxDrops != 0 || rep.DropRule != "max-drops" || rep.Worse != 1 || rep.Equal != 3 || len(rep.Failures) != 1 {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	if !strings.Contains(summary, "gate: fail: searches that got much worse: 1, more than -max-drops 0; each lost at least 0.5 on nDCG@10's scale from 0 to 1\n") {
		t.Fatalf("summary:\n%s", summary)
	}
	if len(rep.Worst) != 1 || !reflect.DeepEqual(rep.Worst[0], regression{QID: "q1", Baseline: 1, Candidate: 0.5, Change: -0.5, Fell: []moved{{"r1", 1, 1, 3}}}) {
		t.Fatalf("worst %+v", rep.Worst)
	}
	if code, _, _ := gateRun(t, f, "-max-loss", "1", "-max-drops", "1"); code != 3 {
		t.Fatalf("-max-drops 1: exit %d", code)
	}
	if code, rep, _ := gateRun(t, f, "-max-loss", "1", "-max-drops", "0", "-drop", "0.6"); code != 3 || rep.WorseByDrop != 0 {
		t.Fatalf("-drop 0.6: exit %d, report %+v", code, rep)
	}
}

func TestFailWhenSignificantlyWorse(t *testing.T) {
	// Every relevant document falls from rank 1 to rank 2: each query loses
	// 1 - 1/log2(3) = 0.37, below -drop, so only the interval fails.
	f := files(t, map[string]string{"qrels": qrels(40), "baseline": run(40, first), "candidate": run(40, func(int) int { return 2 })})
	code, rep, _ := gateRun(t, f)
	if code != 2 || rep.WorseByDrop != 0 || rep.Worse != 40 || rep.Interval[1] >= 0 || len(rep.Failures) != 1 {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	if code, _, _ := gateRun(t, f, "-max-loss", "0.5"); code != 0 {
		t.Fatalf("-max-loss 0.5: exit %d", code)
	}
}

// The interval is the paired t interval within [-1, 1], the range of a
// change in nDCG@k, which is the interval of one query: one query falling
// from rank 1 to rank 3 fails on -max-drops 0 alone.
func TestIntervalOfOneQuery(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(1), "baseline": run(1, first), "candidate": run(1, except(1, 3))})
	code, rep, summary := gateRun(t, f, "-max-drops", "0")
	if code != 2 || rep.Interval != [2]float64{-1, 1} || len(rep.Failures) != 1 || !strings.Contains(summary, "change -0.5000 [-1.0000, +1.0000]") {
		t.Fatalf("exit %d, interval %v, failures %v\n%s", code, rep.Interval, rep.Failures, summary)
	}
}

func TestQueryMissingFromARunScoresZero(t *testing.T) {
	cand := run(4, except(4, 0))
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, first), "candidate": cand})
	code, rep, summary := gateRun(t, f, "-max-drops", "1", "-max-loss", "1")
	if code != 3 || len(rep.MissingCandidate) != 1 || rep.MissingCandidate[0] != "q4" || len(rep.MissingBaseline) != 0 {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	if rep.Worst[0].QID != "q4" || rep.Worst[0].Candidate != 0 {
		t.Fatalf("worst %+v", rep.Worst)
	}
	if !strings.Contains(summary, "1 queries missing from the candidate run") {
		t.Fatalf("summary:\n%s", summary)
	}
}

// A query of the qrels that neither run holds scores 0 in both, and the
// summary counts it for each.
func TestQueryMissingFromBothRuns(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, except(4, 0)), "candidate": run(4, except(4, 0))})
	code, rep, summary := gateRun(t, f)
	if code != 3 || !slices.Equal(rep.MissingBaseline, []string{"q4"}) || !slices.Equal(rep.MissingCandidate, []string{"q4"}) {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	for _, want := range []string{"gate: 1 queries missing from the baseline run, scored 0: q4\n", "gate: 1 queries missing from the candidate run, scored 0: q4\n"} {
		if !strings.Contains(summary, want) {
			t.Errorf("summary:\n%s\nwant %q", summary, want)
		}
	}
}

func TestGroups(t *testing.T) {
	cand := run(4, except(3, 2))
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, first), "candidate": cand,
		"groups": "q1\tnav\nq2\tnav\nq3\ttail\nq4\ttail\nq3\tnav\n"})
	code, rep, _ := gateRun(t, f, "-groups", f["groups"], "-max-loss", "1")
	if code != 3 || len(rep.Groups) != 2 {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	nav, tail := rep.Groups[0], rep.Groups[1]
	if nav.Name != "nav" || nav.Queries != 3 || nav.Worse != 1 || nav.Equal != 2 {
		t.Fatalf("nav %+v", nav)
	}
	if tail.Name != "tail" || tail.Queries != 2 || tail.Worse != 1 || tail.Equal != 1 {
		t.Fatalf("tail %+v", tail)
	}
	// q3, in both groups, falls to rank 2, no large drop, and rises back, no
	// large gain; q4, of tail alone, rises from rank 3 to rank 1, one.
	f["baseline"] = files(t, map[string]string{"b": run(4, except(4, 3))})["b"]
	if _, rep, _ = gateRun(t, f, "-groups", f["groups"]); rep.Groups[0].BetterByDrop != 0 || rep.Groups[1].BetterByDrop != 1 || rep.Groups[1].WorseByDrop != 0 {
		t.Fatalf("large gains by group: %+v", rep.Groups)
	}
}

// ranks gives the queries from..to the rank to and every other query the
// rank rest.
func ranks(from, to, rank, rest int) func(int) int {
	return func(i int) int {
		if from <= i && i <= to {
			return rank
		}
		return rest
	}
}

// inGroup is the lines of a groups file that put the queries from..to into
// the group name.
func inGroup(name string, from, to int) string {
	var b strings.Builder
	for i := from; i <= to; i++ {
		fmt.Fprintf(&b, "q%d\t%s\n", i, name)
	}
	return b.String()
}

// A class of 32 queries that lose their relevant document while the 268
// others rise from rank 3 to rank 1 raises the mean, and the whole passes. As
// a group of -groups the class fails the candidate (D085), and the group of
// 40 others, and the 228 queries of no group, do not. The failures of the
// whole are the same with groups and without.
func TestBrokenGroupFails(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(300), "baseline": run(300, ranks(1, 32, 1, 3)), "candidate": run(300, ranks(1, 32, 11, 1)),
		"groups": inGroup("parentheses", 1, 32) + inGroup("questions", 33, 72)})
	if code, rep, summary := gateRun(t, f); code != 0 || rep.Change <= 0 {
		t.Fatalf("without groups: exit %d\n%s", code, summary)
	}
	code, rep, summary := gateRun(t, f, "-groups", f["groups"])
	if code != 2 || rep.Pass || len(rep.Groups) != 2 || rep.Groups[0].Pass || !rep.Groups[1].Pass || !rep.Groups[1].FailsIfAllZero {
		t.Fatalf("exit %d, report %+v", code, rep)
	}
	want := []string{
		"group parentheses: searches that got much worse: 32, against 0 that got much better; each lost or gained at least 0.5 on nDCG@10's scale from 0 to 1 (sign test, p 2.33e-10, at most 0.0125)",
		"group parentheses: the average search got worse: from 1.0000 to 0.0000 on nDCG@10's scale from 0 to 1, a change of -1.0000 whose 97.5% interval ends at -1.0000, below 0; the worst of the group: q1 1.0000 to 0.0000, q10 1.0000 to 0.0000, q11 1.0000 to 0.0000, q12 1.0000 to 0.0000, q13 1.0000 to 0.0000"}
	if !slices.Equal(rep.Failures, want) {
		t.Errorf("failures %q, want %q", rep.Failures, want)
	}
	for _, line := range []string{"gate: groups: 2, each judged at p 0.0125, 0.025 shared over them, and shown with its 97.5% interval\n", "gate: fail: " + want[0] + "\n"} {
		if !strings.Contains(summary, line) {
			t.Errorf("summary:\n%s\nwant %q", summary, line)
		}
	}
	// With every rank turned around, the whole fails, and so does the group of
	// questions: the whole's failures come first, as without groups.
	f["baseline"], f["candidate"] = f["candidate"], f["baseline"]
	_, alone, _ := gateRun(t, f)
	_, rep, _ = gateRun(t, f, "-groups", f["groups"])
	if n := len(alone.Failures); n != 2 || len(rep.Failures) != n+2 || !slices.Equal(rep.Failures[:n], alone.Failures) || !reflect.DeepEqual(rep.summary, alone.summary) {
		t.Errorf("failures %q with groups, %q without", rep.Failures, alone.Failures)
	}
}

// With twenty groups, the lines of the one that fails are the last.
func TestFailuresStandLast(t *testing.T) {
	groups := ""
	for g := range 20 {
		groups += inGroup(fmt.Sprintf("g%02d", g), 1+20*g, 20+20*g)
	}
	f := files(t, map[string]string{"qrels": qrels(400), "baseline": run(400, ranks(1, 20, 1, 3)), "candidate": run(400, ranks(1, 20, 11, 1)), "groups": groups})
	_, rep, summary := gateRun(t, f, "-groups", f["groups"])
	last := strings.Split(strings.TrimSpace(summary), "\n")
	if last = last[len(last)-2:]; len(rep.Groups) != 20 || !strings.HasPrefix(last[0], "gate: fail: group g00: ") || !strings.HasPrefix(last[1], "gate: fail: group g00: ") {
		t.Fatalf("%d groups, summary\n%s", len(rep.Groups), summary)
	}
}

// Spaces around a group's name do not count, so they make no further group,
// which would lower the level of all; spaces within it do.
func TestSpacesAroundAGroupsName(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, first), "candidate": run(4, first),
		"groups": "q1\tpart number\nq2\tpart number \nq3\t part number\r\nq4\tpartnumber\n", "twice": "q1\tnav\nq1\tnav \n"})
	_, rep, summary := gateRun(t, f, "-groups", f["groups"])
	if len(rep.Groups) != 2 || rep.Groups[0].Name != "part number" || rep.Groups[0].Queries != 3 {
		t.Errorf("summary\n%s", summary)
	}
	if code, _, summary := gateRun(t, f, "-groups", f["twice"]); code != 1 || !strings.HasSuffix(summary, "groups line 2: query q1 listed twice in group nav\n") {
		t.Errorf("q1 twice in nav: exit %d\n%s", code, summary)
	}
}

// The groups share the level: with one group, 6 large drops against no gain
// fail it, p 1/64, and with four, at 0.00625, 7 pass, p 1/128, and 8 fail. A
// query may count in two groups.
func TestGroupsShareTheLevel(t *testing.T) {
	for _, c := range []struct {
		drops, groups int
		pass          bool
	}{{5, 1, true}, {6, 1, false}, {7, 4, true}, {8, 4, false}} {
		groups := ""
		for g := range c.groups {
			groups += inGroup(fmt.Sprint("g", g), 1, 20)
		}
		f := files(t, map[string]string{"qrels": qrels(100), "baseline": run(100, ranks(1, 20, 1, 3)), "candidate": run(100, ranks(1, c.drops, 3, 1)), "groups": groups})
		_, rep, summary := gateRun(t, f, "-groups", f["groups"], "-max-loss", "1")
		if rep.Pass != c.pass || len(rep.Groups) != c.groups || rep.Groups[0].Pass != c.pass || !rep.Groups[0].FailsIfAllZero {
			t.Errorf("%d drops, %d groups: pass %v\n%s", c.drops, c.groups, rep.Pass, summary)
		}
	}
}

// A group that would pass even if every query in it scored 0 is reported so,
// with -must as the way to judge its queries: 5 queries of one group, whose
// sign test has p 1/32 when all drop, though the t interval of their equal
// changes is a point below 0; and 40 queries of which the serving run finds 3
// alone. Six queries that all drop fail.
func TestGroupThatPassesWhenAllIsLost(t *testing.T) {
	for _, c := range []struct {
		name        string
		size, found int
		fails       bool
	}{{"five", 5, 5, false}, {"three found of 40", 40, 3, false}, {"six", 6, 6, true}} {
		serving := func(i int) int {
			switch {
			case i <= c.found:
				return 1
			case i <= c.size:
				return 11
			}
			return 3
		}
		f := files(t, map[string]string{"qrels": qrels(200), "baseline": run(200, serving), "candidate": run(200, ranks(1, c.size, 11, 1)), "groups": inGroup("rare", 1, c.size)})
		code, rep, summary := gateRun(t, f, "-groups", f["groups"])
		if g := rep.Groups[0]; code != map[bool]int{false: 0, true: 2}[c.fails] || g.FailsIfAllZero != c.fails || g.Pass == c.fails {
			t.Errorf("%s: exit %d, group %+v", c.name, code, g)
		}
		want := fmt.Sprintf("gate: group rare would pass even if none of its %d queries found anything; give them to -must, which judges each alone\n", c.size)
		if strings.Contains(summary, want) == c.fails {
			t.Errorf("%s: summary\n%s\nline %q", c.name, summary, want)
		}
	}
}

// The condition on a group's size is at the level the groups share: 7 queries
// that all drop, p 1/128, fail as one group and pass as one of four, whose
// t interval of equal changes is a point below 0 too. 8 fail as one of four.
func TestGroupSizeAtTheSharedLevel(t *testing.T) {
	for _, c := range []struct {
		size, groups int
		fails        bool
	}{{7, 1, true}, {7, 4, false}, {8, 4, true}} {
		groups := inGroup("rare", 1, c.size)
		for g := 1; g < c.groups; g++ {
			groups += inGroup(fmt.Sprint("other", g), 30*g, 30*g+20)
		}
		f := files(t, map[string]string{"qrels": qrels(200), "baseline": run(200, ranks(1, c.size, 1, 3)), "candidate": run(200, ranks(1, c.size, 11, 1)), "groups": groups})
		_, rep, summary := gateRun(t, f, "-groups", f["groups"])
		if g := rep.Groups[len(rep.Groups)-1]; g.Name != "rare" || g.Pass == c.fails || g.FailsIfAllZero != c.fails || rep.Pass == c.fails {
			t.Errorf("%d queries in one of %d groups: %+v\n%s", c.size, c.groups, g, summary)
		}
	}
}

// A group can fail on a loss that is smaller and more even than the loss of
// everything, which it would pass: of 8 queries, the serving run finds two at
// rank 1 and two at rank 10. When these fall to rank 2 and out of the top 10,
// the group fails, and the report still says that it would pass at 0.
func TestGroupThatFailsOnASmallerLoss(t *testing.T) {
	at := func(top, tenth int) func(int) int {
		return func(i int) int {
			return map[bool]int{true: top, false: map[bool]int{true: tenth, false: 11}[i <= 4]}[i <= 2]
		}
	}
	f := files(t, map[string]string{"qrels": qrels(8) + "q9 0 r9 1\nq10 0 r10 1\n", "baseline": run(8, at(1, 10)) + "q9 Q0 r9 1 9 t\nq10 Q0 r10 1 9 t\n",
		"candidate": run(8, at(2, 11)) + "q9 Q0 r9 1 9 t\nq10 Q0 r10 1 9 t\n", "groups": inGroup("a", 1, 8)})
	note := "gate: group a would pass even if none of its 8 queries found anything"
	if _, rep, summary := gateRun(t, f, "-groups", f["groups"]); rep.Groups[0].Pass || rep.Groups[0].FailsIfAllZero || strings.Contains(summary, note) {
		t.Errorf("a smaller loss: %+v\n%s", rep.Groups[0], summary)
	}
	f["candidate"] = files(t, map[string]string{"c": run(8, at(11, 11)) + "q9 Q0 r9 1 9 t\nq10 Q0 r10 1 9 t\n"})["c"]
	if _, rep, summary := gateRun(t, f, "-groups", f["groups"]); !rep.Groups[0].Pass || !strings.Contains(summary, note) {
		t.Errorf("everything lost: %+v\n%s", rep.Groups[0], summary)
	}
}

// The sentence of a failed group names the group's own worst queries: 25
// queries of no group lose everything and fill the lists of the worst of the
// whole, and the 40 of the group fall from rank 1 to rank 2.
func TestFailedGroupNamesItsWorst(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(400), "baseline": run(400, ranks(1, 65, 1, 3)), "groups": inGroup("a", 26, 65),
		"candidate": run(400, func(i int) int {
			return map[bool]int{true: 11, false: map[bool]int{true: 2, false: 1}[i <= 65]}[i <= 25]
		})})
	_, rep, summary := gateRun(t, f, "-groups", f["groups"])
	want := "; the worst of the group: q26 1.0000 to 0.6309, q27 1.0000 to 0.6309, q28 1.0000 to 0.6309, q29 1.0000 to 0.6309, q30 1.0000 to 0.6309"
	if n := len(rep.Failures); n != 1 || !strings.HasSuffix(rep.Failures[0], want) || !strings.HasSuffix(summary, want+"\n") {
		t.Errorf("failures %q, want one that ends %q", rep.Failures, want)
	}
}

// A file of -groups or -must without an entry would judge nothing, and is an
// error.
func TestFilesWithoutAnEntry(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, first), "candidate": run(4, first), "empty": "", "blank": "\n\n"})
	for _, name := range []string{"empty", "blank"} {
		for flag, want := range map[string]string{"-groups": "the file holds no group, so -groups would judge nothing", "-must": "the file holds no query, so -must would judge nothing"} {
			if code, _, summary := gateRun(t, f, flag, f[name]); code != 1 || summary != "gate: "+f[name]+": "+want+"\n" {
				t.Errorf("%s, %s: exit %d, stderr %q", flag, name, code, summary)
			}
		}
	}
}

// What the other flags mean for a group. -max-drops counts the drops over
// the whole, so a group is judged on its mean alone; -max-loss allows each group
// as much, as a share of its own mean in the serving run.
func TestGroupsWithTheOtherRules(t *testing.T) {
	// 8 of the group's 100 queries fall from rank 1 to rank 3, by 0.5, and 8
	// others rise from rank 2 to rank 1, by 0.37; every query of no group rises
	// from rank 3 to rank 1.
	serving := func(i int) int {
		switch {
		case i <= 8 || 17 <= i && i <= 100:
			return 1
		case i <= 16:
			return 2
		}
		return 3
	}
	f := files(t, map[string]string{"qrels": qrels(300), "groups": inGroup("a", 1, 100), "baseline": run(300, serving),
		"candidate": run(300, ranks(1, 8, 3, 1)), "same": run(300, ranks(1, 100, 1, 3)), "low": run(300, ranks(1, 100, 2, 1))})
	if _, rep, _ := gateRun(t, f, "-groups", f["groups"]); rep.Pass || len(rep.Failures) != 1 || !strings.HasPrefix(rep.Failures[0], "group a: searches that got much worse: 8, against 0") {
		t.Errorf("sign test: failures %q", rep.Failures)
	}
	if _, rep, _ := gateRun(t, f, "-groups", f["groups"], "-max-drops", "8"); !rep.Pass || !rep.Groups[0].FailsIfAllZero {
		t.Errorf("-max-drops 8: failures %q", rep.Failures)
	}
	// Every query of the group falls by 0.3691 from 1, and the others rise.
	f["baseline"], f["candidate"] = f["same"], f["low"]
	for _, c := range []struct {
		loss  string
		pass  bool
		below string
	}{{"0.36", false, "ends at -0.3691, below -0.36 (-max-loss); "}, {"0.37", true, ""}, {"36%", false, "ends at -0.3691, below -0.36 (-max-loss); "}, {"37%", true, ""}, {"0", false, "ends at -0.3691, below 0 (-max-loss); "}} {
		_, rep, summary := gateRun(t, f, "-groups", f["groups"], "-max-loss", c.loss, "-max-drops", "0")
		if rep.Pass != c.pass || !c.pass && !strings.Contains(summary, c.below) {
			t.Errorf("-max-loss %s: failures %q, want %q", c.loss, rep.Failures, c.below)
		}
	}
}

// With runs of rebuilds, a group is allowed what the rebuilds move in its own
// queries: 8 large drops where a rebuild has 8 in the group pass, and fail
// where the rebuild has them in no group. The mean of the group is allowed the
// change between the runs in the group.
func TestGroupsWithinTheirRebuildFloor(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(200), "groups": inGroup("a", 1, 100), "baseline": run(200, first),
		"in": run(200, ranks(1, 8, 3, 1)), "out": run(200, ranks(101, 108, 3, 1)), "candidate": run(200, ranks(5, 12, 3, 1))})
	_, rep, _ := gateRun(t, f, "-groups", f["groups"], "-baseline", f["in"])
	if g := rep.Groups[0]; !rep.Pass || g.RebuildFloor == nil || g.RebuildFloor.WorseByDrop != 8 || fmt.Sprintf("%.4f", g.RebuildFloor.Change) != "-0.0400" {
		t.Errorf("rebuild moves the group: failures %q, floor %+v", rep.Failures, g.RebuildFloor)
	}
	_, rep, _ = gateRun(t, f, "-groups", f["groups"], "-baseline", f["out"])
	if g := rep.Groups[0]; rep.Pass || g.Pass || g.RebuildFloor.WorseByDrop != 0 || len(rep.Failures) != 2 || !strings.HasPrefix(rep.Failures[0], "group a: searches that got much worse: 8, against 0 that got much better, and more than the rebuild floor 0;") {
		t.Errorf("rebuild moves others: failures %q, floor %+v", rep.Failures, g.RebuildFloor)
	}
}

func TestReportToFile(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(6), "baseline": run(6, first), "candidate": run(6, first)})
	out := filepath.Join(t.TempDir(), "report.json")
	var stdout, stderr bytes.Buffer
	args := []string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"], "-out", out}
	if code := gate(args, &stdout, &stderr); code != 0 || stdout.Len() != 0 {
		t.Fatalf("exit %d, stdout %q", code, stdout.String())
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	var rep report
	if err := json.Unmarshal(b, &rep); err != nil || !rep.Pass {
		t.Fatalf("report %s: %v", b, err)
	}
}

// The summary names the five queries that lose the most, the largest drop
// first, with their scores, whether the report goes to stdout or to -out:
// q<i>'s relevant document falls from rank 1 to rank i, so q7 loses the most
// and q2 the least, and the worst are last in ID order. -worst below 5
// shortens the list, and with no query worse there is none.
func TestSummaryNamesTheWorstQueries(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(7), "baseline": run(7, first), "candidate": run(7, func(i int) int { return i })})
	out := filepath.Join(t.TempDir(), "report.json")
	five := "gate: worst queries: q7 1.0000 to 0.3333, q6 1.0000 to 0.3562, q5 1.0000 to 0.3869, q4 1.0000 to 0.4307, q3 1.0000 to 0.5000\n"
	for _, c := range []struct {
		extra []string
		want  string
	}{
		{nil, five},
		{[]string{"-out", out}, five},
		{[]string{"-worst", "2"}, "gate: worst queries: q7 1.0000 to 0.3333, q6 1.0000 to 0.3562\n"},
		{[]string{"-worst", "0"}, ""},
		{[]string{"-candidate", f["baseline"]}, ""},
	} {
		var stdout, stderr bytes.Buffer
		gate(append([]string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"]}, c.extra...), &stdout, &stderr)
		got := ""
		for line := range strings.Lines(stderr.String()) {
			if strings.HasPrefix(line, "gate: worst queries") {
				got += line
			}
		}
		if got != c.want {
			t.Errorf("%v: got %q, want %q in\n%s", c.extra, got, c.want, stderr.String())
		}
	}
	// The report's list is cut to -worst after it is sorted.
	if _, rep, _ := gateRun(t, f, "-worst", "1"); len(rep.Worst) != 1 || rep.Worst[0].QID != "q7" {
		t.Errorf("-worst 1: %+v", rep.Worst)
	}
}

// Each line that names a query has its text beside the ID where -queries gives it: on
// one line, without what a terminal or GitHub would take for a command, and cut after
// 60 characters. The line of the worst queries has the IDs alone, since those below it
// have the texts. A query without a text, and one whose text is blank, is an ID.
func TestLinesNameTheTextOfAQuery(t *testing.T) {
	part := ""
	for i := 1; i <= 7; i++ {
		part += fmt.Sprintf("q%d\tparts\n", i)
	}
	candidate := run(20, func(i int) int { return [21]int{1: 1, 11, 11, 11, 11, 11, 11, 11, 0, 0}[i] + i/11 })
	f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(21, first), "candidate": candidate + "q10 Q0 none 1 0 none\n", "short": run(8, first), "groups": part, "must": "q8\nq7\n",
		"queries": `{"q2": "red\n::error::shoes\u001b[0m\u2028now", "q7": "` + strings.Repeat("é", 60) + `", "q8": "` + strings.Repeat("é", 61) + `", "q9": "lamp \"x\"", "q10": "rug", "q11": "mat", "q21": "new", "q6": " \n"}`})
	code, rep, summary := gateRun(t, f, "-queries", f["queries"], "-groups", f["groups"], "-must", f["must"])
	q7, q8 := `q7 "`+strings.Repeat("é", 60)+`"`, `q8 "`+strings.Repeat("é", 60)+`…"`
	for _, want := range []string{
		"gate: 1 queries missing from the candidate run, scored 0: q9 \"lamp \\\"x\\\"\"\n",
		"gate: 1 queries without a result in the candidate run, scored 0: q10 \"rug\"\n",
		"gate: 1 queries of the runs are not in the qrels and do not count: q21 \"new\"\n",
		"gate: worst queries: q10 1.0000 to 0.0000, q2 1.0000 to 0.0000, q3 1.0000 to 0.0000, ",
		"gate: q2 \"red ::error::shoes [0m now\": relevant documents that fell: ",
		"gate: fail: searches of -must with no relevant document left in the top 10: 2, " + q7 + ", " + q8 + "\n",
		"gate: fail: searches that the candidate's run lacks, with good results in the baseline's: 1, q9 \"lamp \\\"x\\\"\"; each ",
		"; the worst of the group: q2 \"red ::error::shoes [0m now\" 1.0000 to 0.0000, q3 1.0000 to 0.0000, q4 1.0000 to 0.0000, q5 1.0000 to 0.0000, q6 1.0000 to 0.0000; the candidate found nothing for 1 queries that scored above 0 in the baseline run: q10 \"rug\"\n",
	} {
		if !strings.Contains(summary, want) {
			t.Errorf("want %q in\n%s", want, summary)
		}
	}
	if code != 2 || rep.Worst[1].Query != "red\n::error::shoes\x1b[0m\u2028now" {
		t.Errorf("exit %d, the report's query %q", code, rep.Worst[1].Query)
	}
	f["baseline"] = f["short"]
	if _, _, summary := gateRun(t, f, "-queries", f["queries"]); !strings.Contains(summary, `holds: q11 "mat", q12, q13, q14, q15 and 5 more; `) {
		t.Errorf("a serving run cut short:\n%s", summary)
	}
	// So have the errors on ranks and on document IDs, and the last line where neither
	// run has a relevant document.
	g := files(t, map[string]string{"qrels": "q2 0 r 1\nq2 0 s 0\n", "first": "q2 Q0 r 1 2 t\n", "neither": "q2 Q0 s 1 2 t\n", "ranks": "q2 Q0 s 1 2 t\nq2 Q0 r 2 3 t\nq2 Q0 x 3 1 t\n", "other": "q2 Q0 x 1 2 t\n"})
	for name, c := range map[string]struct{ baseline, candidate, want string }{
		"ranks":     {"first", "ranks", ": query %s has s at rank 1 with the score 2 and r at rank 2 with 3; "},
		"documents": {"first", "other", "; for query %s it has x where the qrels have r\n"},
		"neither":   {"neither", "neither", ": " + g["qrels"] + " has query %s with document r, and " + g["neither"] + " query %[1]s with document s\n"},
	} {
		want := fmt.Sprintf(c.want, `q2 "red ::error::shoes [0m now"`)
		var stderr bytes.Buffer
		if gate([]string{"-qrels", g["qrels"], "-baseline", g[c.baseline], "-candidate", g[c.candidate], "-queries", f["queries"]}, io.Discard, &stderr); !strings.Contains(stderr.String(), want) {
			t.Errorf("%s: want %q in\n%s", name, want, stderr.String())
		}
	}
}

// A report that cannot be written, to a file or to stdout, is an error even
// where the candidate passes: a job that reads the report would find none,
// or an old one.
// The summary and the report say which relevant documents of the baseline's top
// k stand lower in the candidate's run, or are not in it, with their places in
// the two whole runs. In q1 a falls out of the top 10, b, c and e are gone, d rises,
// s stays at rank 7 and the grade of n is 0. The summary names three, and the report all four. In
// q2 nothing relevant falls that was below the baseline's top 10. -queries gives
// the text of q1 alone.
func TestRelevantDocumentsThatFell(t *testing.T) {
	list := func(qid, docs string) string {
		var b strings.Builder
		for i, d := range strings.Fields(docs) {
			fmt.Fprintf(&b, "%s Q0 %s %d %d t\n", qid, d, i+1, 100-i)
		}
		return b.String()
	}
	f := files(t, map[string]string{
		"qrels":     "q1 0 a 2\nq1 0 b 1\nq1 0 c 1\nq1 0 d 1\nq1 0 e 1\nq1 0 s 1\nq1 0 n 0\nq2 0 g 1\nq2 0 h 1\n",
		"baseline":  list("q1", "a n b c d e s") + list("q2", "g u1 u2 u3 u4 u5 u6 u7 u8 u9 h"),
		"candidate": list("q1", "d v1 v2 v3 v4 v5 s v7 v8 v9 v10 a") + list("q2", "u1 g u2 u3"),
		"queries":   `{"q1": "red \"shoes\"", "q3": "blue"}`})
	want := [][]moved{{{"a", 2, 1, 12}, {"b", 1, 3, 0}, {"c", 1, 4, 0}, {"e", 1, 6, 0}}, {{"g", 1, 1, 2}}}
	for text, extra := range map[string][]string{"": nil, "red \"shoes\"": {"-queries", f["queries"]}} {
		_, rep, summary := gateRun(t, f, extra...)
		if len(rep.Worst) != 2 || rep.Worst[0].Query != text || rep.Worst[1].Query != "" || !reflect.DeepEqual([][]moved{rep.Worst[0].Fell, rep.Worst[1].Fell}, want) {
			t.Errorf("%v: %+v, want %v", extra, rep.Worst, want)
		}
		name := "q1"
		if text != "" {
			name += ` "red \"shoes\""`
		}
		lines := "gate: " + name + ": relevant documents that fell: a from place 1 to 12, b from place 3 to none, c from place 4 to none and 1 more\ngate: q2: relevant documents that fell: g from place 1 to 2\ngate: cannot tell: "
		if !strings.Contains(summary, lines) {
			t.Errorf("%v: want\n%sin\n%s", extra, lines, summary)
		}
	}
	if _, rep, summary := gateRun(t, f, "-worst", "1"); len(rep.Worst) != 1 || strings.Contains(summary, "gate: q2: ") {
		t.Errorf("-worst 1: %+v\n%s", rep.Worst, summary)
	}
}

func TestReportThatCannotBeWritten(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(2), "baseline": run(2, first), "candidate": run(2, first)})
	args := []string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"]}
	out := filepath.Join(t.TempDir(), "absent", "report.json")
	var stderr bytes.Buffer
	if code := gate(append(args, "-out", out), io.Discard, &stderr); code != 1 || !strings.Contains(stderr.String(), out) {
		t.Errorf("-out in a directory that does not exist: exit %d, stderr %q", code, stderr.String())
	}
	stderr.Reset()
	if code := gate(args, fullWriter{}, &stderr); code != 1 || !strings.Contains(stderr.String(), "no space") {
		t.Errorf("stdout full: exit %d, stderr %q", code, stderr.String())
	}
}

// fullWriter fails every write, as a full disk does.
type fullWriter struct{}

func (fullWriter) Write([]byte) (int, error) { return 0, errors.New("no space") }

func TestErrorsExitOne(t *testing.T) {
	good := map[string]string{"qrels": qrels(2), "baseline": run(2, first), "candidate": run(2, first)}
	for name, c := range map[string]struct {
		change map[string]string
		extra  []string
	}{
		"malformed run":      {map[string]string{"candidate": "q1 Q0 r1 1 x t\n"}, nil},
		"malformed qrels":    {map[string]string{"qrels": "q1 r1 1\n"}, nil},
		"empty qrels":        {map[string]string{"qrels": ""}, nil},
		"must not in qrels":  {map[string]string{"must": "q9\n"}, []string{"-must", "must"}},
		"must not relevant":  {map[string]string{"qrels": qrels(2) + "q3 0 r3 0\n", "must": "q3\n"}, []string{"-must", "must"}},
		"group not in qrels": {map[string]string{"groups": "q9\tnav\n"}, []string{"-groups", "groups"}},
		"malformed group":    {map[string]string{"groups": "q1 nav\n"}, []string{"-groups", "groups"}},
		"missing file":       {nil, []string{"-must", "nofile"}},
		"unknown flag":       {nil, []string{"-mean"}},
	} {
		contents := map[string]string{}
		for k, v := range good {
			contents[k] = v
		}
		for k, v := range c.change {
			contents[k] = v
		}
		f := files(t, contents)
		f["nofile"] = filepath.Join(t.TempDir(), "absent")
		var extra []string
		for _, a := range c.extra {
			if p, ok := f[a]; ok {
				a = p
			}
			extra = append(extra, a)
		}
		if code, _, summary := gateRun(t, f, extra...); code != 1 || !strings.Contains(summary, "gate") {
			t.Errorf("%s: exit %d, stderr %q", name, code, summary)
		}
	}
	var stdout, stderr bytes.Buffer
	if code := gate([]string{"-baseline", "b"}, &stdout, &stderr); code != 1 {
		t.Errorf("no -qrels: exit %d", code)
	}
}

func TestEqualAtFourDecimals(t *testing.T) {
	// 0.50001 and 0.50004 both print as 0.5000; 0.7 - 0.2 is below 0.5 in
	// floating point, and a drop of 0.5000 as printed.
	rep := compare([]pair{{"a", 0.50001, 0.50004}, {"b", 0.7, 0.2}, {"c", 0.3, 0.30006}}, nil, nil, nil, nil, defaults())
	if rep.Equal != 1 || rep.Better != 1 || rep.Worse != 1 || rep.WorseByDrop != 1 {
		t.Fatalf("got %+v", rep.summary)
	}
}

// The per-query nDCG@10 of NQ's hybrid and of gte over its top 20, as
// committed: the counts the comparison gives and the change in the mean, as
// docs/BENCHMARKS.md prints them, and the paired t interval, where
// BENCHMARKS.md prints the paired bootstrap's [+0.1025, +0.1222].
func TestNQHybridAgainstGte(t *testing.T) {
	read := func(name string) []eval.StageQuery {
		f, err := os.Open(filepath.Join("..", "..", "results", "rerank", "perquery", name))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close() //nolint:errcheck // read-only
		qs, err := eval.ReadStageQueries(f)
		if err != nil {
			t.Fatal(err)
		}
		return qs
	}
	base, cand := read("nq.hybrid.tsv"), read("nq.hybrid.gte-k20.tsv")
	var pairs []pair
	for i, b := range base {
		if cand[i].QID != b.QID {
			t.Fatalf("line %d: %s against %s", i+2, cand[i].QID, b.QID)
		}
		pairs = append(pairs, pair{b.QID, b.NDCG10, cand[i].NDCG10})
	}
	rep := compare(pairs, nil, nil, nil, nil, defaults())
	got := fmt.Sprintf("%d %d %d %d %d %+.4f [%+.4f, %+.4f]", rep.Queries, rep.Better, rep.Equal, rep.Worse, rep.WorseByDrop,
		rep.Change, rep.Interval[0], rep.Interval[1])
	if want := "3452 1448 1455 549 83 +0.1123 [+0.1026, +0.1221]"; got != want {
		t.Fatalf("got %s, want %s", got, want)
	}
	// Its 83 large drops stand against 480 large gains: it passes, and the
	// summary's first line gives both numbers.
	if !rep.Pass || rep.BetterByDrop != 480 || rep.SignTestP < 0.999 || len(rep.Worst) != 20 {
		t.Fatalf("pass %v, %d large gains, p %v, %d worst", rep.Pass, rep.BetterByDrop, rep.SignTestP, len(rep.Worst))
	}
	if line, _, _ := strings.Cut(summaryText(rep), "\n"); !strings.HasSuffix(line, "549 worse, 83 worse by at least 0.5, 480 better by at least 0.5") {
		t.Fatalf("first line %q", line)
	}
	opt := defaults()
	opt.countRule, opt.maxDrops = true, 0
	if rep := compare(pairs, nil, nil, nil, nil, opt); rep.Pass || len(rep.Failures) != 1 {
		t.Fatalf("-max-drops 0: pass %v, failures %v", rep.Pass, rep.Failures)
	}
	// A run of gte's cut short, without the last 759 queries: the mean and the
	// sign test pass it, and the queries it lacks fail it.
	var lacks []string
	for i := len(pairs) - 759; i < len(pairs); i++ {
		pairs[i].Candidate = 0
		lacks = append(lacks, pairs[i].QID)
	}
	rep = compare(pairs, nil, nil, lacks, nil, defaults())
	if rep.Pass || len(rep.Failures) != 1 || !strings.Contains(rep.Failures[0], "searches that the candidate's run lacks, ") || rep.SignTestP <= level || rep.Interval[1] < 0 {
		t.Fatalf("cut short: pass %v, failures %v, p %v, interval %v", rep.Pass, rep.Failures, rep.SignTestP, rep.Interval)
	}
}

// With one baseline and -max-drops 0, the exit status, 2, the report and the summary are as
// e3d83f5 gave them, byte for byte, from the files below, but for q6 and
// what is new since. e3d83f5's baseline lacked q6, and the gate now requires
// the first baseline to hold every query of the qrels the candidate holds
// (D074), so the baseline holds it with an unjudged document, which scores
// the same 0 and leaves q6 out of missing_from_baseline and out of the
// summary's line of queries missing from the baseline. The report's
// unjudged, 1 − Judged@k of each run (D076), and judged_only, nDCG@k on
// judged documents only (D077), are new, as are the summary's second and
// third lines, which give them, its line of the worst queries and, with the
// sign test of D082, better_by_drop, drop_rule and sign_test_p. The groups'
// interval, verdict and lines are D085's, the failures' sentences D088's, and the
// name of the missing query D125's. The qrels have a 0 for a document that neither run
// holds, without which the hint of D142 would come.
func TestOneBaselineAsBefore(t *testing.T) {
	cand := run(6, func(i int) int { return [7]int{0, 3, 11, 1, 2, 0, 1}[i] })
	f := files(t, map[string]string{"qrels": relevantAlone(6) + "q1 0 other 0\n", "baseline": run(6, except(6, 0)) + "q6 Q0 u1 1 99 t\n", "candidate": cand,
		"groups": "q1\tnav\nq2\tnav\nq3\ttail\nq4\ttail\nq5\ttail\n", "must": "q2\n"})
	args := []string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"], "-groups", f["groups"], "-must", f["must"], "-max-drops", "0"}
	var stdout, stderr bytes.Buffer
	if code := gate(args, &stdout, &stderr); code != 2 {
		t.Fatalf("exit %d", code)
	}
	for name, got := range map[string][]byte{"one-baseline.json": stdout.Bytes(), "one-baseline.txt": stderr.Bytes()} {
		want, err := os.ReadFile(filepath.Join("testdata", name))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s: got\n%s\nwant\n%s", name, got, want)
		}
	}
}

// A file that starts with a UTF-8 byte order mark, as Windows PowerShell
// and Excel's CSV UTF-8 write one, gives the exit status, the report and the
// summary of the same file without it.
func TestByteOrderMark(t *testing.T) {
	contents := map[string]string{"qrels": qrels(6), "baseline": run(6, except(6, 0)) + "q6 Q0 u1 1 99 t\n", "rebuild": run(6, first),
		"candidate": run(6, func(i int) int { return [7]int{0, 3, 11, 1, 2, 0, 1}[i] }),
		"groups":    "q1\tnav\nq2\tnav\nq3\ttail\nq4\ttail\nq5\ttail\n", "must": "q2\n"}
	f := files(t, contents)
	args := []string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-baseline", f["rebuild"], "-candidate", f["candidate"], "-groups", f["groups"], "-must", f["must"]}
	gateOut := func() string {
		var stdout, stderr bytes.Buffer
		code := gate(args, &stdout, &stderr)
		return fmt.Sprintf("exit %d\n%s%s", code, stdout.String(), stderr.String())
	}
	want := gateOut()
	for name, c := range contents {
		for _, marked := range []string{c, asJSON(c)} { // -groups and -must have no JSON form
			if marked == "" {
				continue
			}
			if err := os.WriteFile(f[name], []byte("\ufeff"+marked), 0o644); err != nil {
				t.Fatal(err)
			}
			if got := gateOut(); got != want {
				t.Errorf("%s with a byte order mark: got\n%s\nwant\n%s", name, got, want)
			}
		}
		if err := os.WriteFile(f[name], []byte(c), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// A file compressed with gzip, as a .gz file is, reads as the file it holds:
// with the qrels, both runs, -groups and -must so compressed, the exit
// status, the report and the summary are those of the files as they are.
func TestGzipFiles(t *testing.T) {
	contents := map[string]string{"qrels": qrels(6), "baseline": run(6, except(6, 0)) + "q6 Q0 u1 1 99 t\n",
		"candidate": run(6, func(i int) int { return [7]int{0, 3, 11, 1, 2, 0, 1}[i] }),
		"groups":    "q1\tnav\nq2\tnav\nq3\ttail\nq4\ttail\nq5\ttail\n", "must": "q2\n"}
	gz := map[string]string{}
	for name, c := range contents {
		var b bytes.Buffer
		w := gzip.NewWriter(&b)
		if _, err := w.Write([]byte(c)); err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		gz[name+".gz"] = b.String()
	}
	gzipped := files(t, gz)
	for name := range contents {
		gzipped[name] = gzipped[name+".gz"]
	}
	gateOut := func(f map[string]string) string {
		var stdout, stderr bytes.Buffer
		code := gate([]string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"], "-groups", f["groups"], "-must", f["must"]}, &stdout, &stderr)
		return fmt.Sprintf("exit %d\n%s%s", code, stdout.String(), stderr.String())
	}
	if got, want := gateOut(gzipped), gateOut(files(t, contents)); got != want {
		t.Fatalf("gzip: got\n%s\nwant\n%s", got, want)
	}
}

// A file compressed with gzip and cut short, as a download that stops can
// leave it, is an error that gives gzip's unexpected EOF, in place of an
// error on the line the cut ends, which is whole in the file before the cut.
func TestGzipFileCutShort(t *testing.T) {
	contents := map[string]string{"qrels": qrels(40), "baseline": run(40, first), "candidate": run(40, func(i int) int { return 1 + i%5 })}
	for _, name := range []string{"qrels", "baseline", "candidate"} {
		for _, c := range []string{contents[name], asJSON(contents[name])} {
			var b bytes.Buffer
			w := gzip.NewWriter(&b)
			if _, err := w.Write([]byte(c)); err != nil {
				t.Fatal(err)
			}
			if err := w.Close(); err != nil {
				t.Fatal(err)
			}
			f := files(t, contents)
			if err := os.WriteFile(f[name], b.Bytes()[:b.Len()/2], 0o644); err != nil {
				t.Fatal(err)
			}
			if code, _, summary := gateRun(t, f); code != 1 || summary != "gate: "+f[name]+": unexpected EOF\n" {
				t.Errorf("%s cut short: exit %d, stderr %q", name, code, summary)
			}
		}
	}
}

// A qrels or run file in UTF-16, as Windows PowerShell 5.1's > writes one,
// is an error that names the encoding, in either byte order, with a byte
// order mark or without one, which the first line tells: a document ID
// below it, Ω, has no byte 0.
func TestUTF16Files(t *testing.T) {
	contents := map[string]string{"qrels": qrels(2) + "q2 0 Ω 0\n", "baseline": run(2, first) + "q2 Q0 Ω 2 1 t\n", "candidate": run(2, first) + "q2 Q0 Ω 2 1 t\n"}
	for _, order := range []binary.AppendByteOrder{binary.LittleEndian, binary.BigEndian} {
		for _, mark := range []string{"\ufeff", ""} {
			for name, trec := range contents {
				for _, c := range []string{trec, asJSON(trec)} {
					var b []byte
					for _, u := range utf16.Encode([]rune(mark + c)) {
						b = order.AppendUint16(b, u)
					}
					f := files(t, contents)
					if err := os.WriteFile(f[name], b, 0o644); err != nil {
						t.Fatal(err)
					}
					code, _, summary := gateRun(t, f)
					if want := "gate: " + f[name] + " is in UTF-16; save it as UTF-8, as with Out-File -Encoding utf8 in Windows PowerShell\n"; code != 1 || summary != want {
						t.Errorf("%s in %v, mark %q: exit %d, stderr %q, want %q", c, order, mark, code, summary, want)
					}
				}
			}
		}
	}
}

// A qrels or run file compressed with bzip2, xz or zstd, which the gate does
// not read, is an error that names the format, told by its magic bytes.
func TestOtherCompressions(t *testing.T) {
	contents := map[string]string{"qrels": qrels(2), "baseline": run(2, first), "candidate": run(2, first)}
	for format, head := range map[string]string{"bzip2": "BZh91AY&SY\x8a\x1f", "xz": "\xfd7zXZ\x00\x00\x04", "zstd": "\x28\xb5\x2f\xfd\x24\x10"} {
		for name := range contents {
			f := files(t, contents)
			if err := os.WriteFile(f[name], []byte(head), 0o644); err != nil {
				t.Fatal(err)
			}
			code, _, summary := gateRun(t, f)
			if want := "gate: " + f[name] + " is compressed with " + format + ", which the gate does not read; decompress it, or compress it with gzip\n"; code != 1 || summary != want {
				t.Errorf("%s in %s: exit %d, stderr %q, want %q", name, format, code, summary, want)
			}
		}
	}
}

// A run or qrels file in CSV, or in JSON of another form than the gate reads,
// is an error that names the file and says what to write. gateRun reads each
// other test's files in JSON too.
func TestJSONAndCSVFiles(t *testing.T) {
	const convert = " is CSV; write it as a TREC "
	for _, c := range []struct{ name, text, want string }{
		{"qrels", "query_id,doc_id,relevance\nq1,r1,1\n", convert},
		{"candidate", "q1,r1,1,0.9\nq2,r2,1,0.9\n", convert},
		{"qrels", `[{"query_id": "q1"}]`, ` is JSON of another form; write it as {"q1": {"d1": 1}}, `},
		{"baseline", `{"query_id":"q1","score":0.9}`, ` is JSON of another form, with q1 at "/query_id"; write it as {"q1": {"d1": 0.9}}, `},
		{"candidate", `{"q1": {"r1": 0.9}} {"q2": {"r2": 0.9}}`, " holds a second JSON value after the first\n"},
	} {
		contents := map[string]string{"qrels": qrels(2), "baseline": run(2, first), "candidate": run(2, first)}
		contents[c.name] = c.text
		f := files(t, contents)
		code, _, summary := gateRun(t, f)
		if !strings.HasPrefix(summary, "gate: "+f[c.name]+": ") || !strings.Contains(summary, c.want) || strings.Contains(summary, "docs/OWN-DATA.md#convert-a-json-or-csv-file") != (c.want == convert) || code != 1 {
			t.Errorf("%s, %s: exit %d, stderr %q", c.name, c.text, code, summary)
		}
	}
	doc, err := os.ReadFile(filepath.Join("..", "..", "docs", "OWN-DATA.md"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(doc), "\n## Convert a JSON or CSV file") {
		t.Error("docs/OWN-DATA.md has no section the error points to")
	}
}

// An ID may hold spaces in JSON, in the runs, the qrels, -groups and -must, and
// {} says that a query was run and found nothing. In a TREC file such an ID
// makes a field too many, and the error says what to do; a line short of a field
// has no such hint.
func TestIDsWithSpaces(t *testing.T) {
	var judged, found []string
	for i := 1; i <= 7; i++ {
		judged = append(judged, fmt.Sprintf(`"red shoes %d": {"sku %d": 1}`, i, i))
		found = append(found, fmt.Sprintf(`"red shoes %d": {"sku %d": 0.9, "sku 0": 0.5}`, i, i))
	}
	object := func(members ...string) string { return "{" + strings.Join(members, ", ") + "}" }
	f := files(t, map[string]string{"qrels": object(judged...), "baseline": object(found...), "candidate": object(append(found[:6:6], `"red shoes 7": {}`)...),
		"groups": "red shoes 7\tred ones\n", "must": "red shoes 7\n"})
	code, rep, summary := gateRun(t, f, "-groups", f["groups"], "-must", f["must"])
	if code != 2 || !slices.Equal(rep.MustLost, []string{"red shoes 7"}) || !slices.Equal(rep.MissingCandidate, []string{"red shoes 7"}) || rep.Equal != 6 || rep.Groups[0].Worse != 1 {
		t.Errorf("exit %d, %+v\n%s", code, rep, summary)
	}
	f["baseline"], f["candidate"] = f["candidate"], f["baseline"]
	if code, rep, summary := gateRun(t, f); code != 3 || rep.Better != 1 {
		t.Errorf("found nothing in the serving run: exit %d\n%s", code, summary)
	}
	const hint = `; if an ID holds a space, write the file as JSON, which takes any ID: {"q1": {"d1": `
	for name, line := range map[string]string{"qrels": "red shoes 0 r1 1\n", "candidate": "q1 Q0 sku 1 1 0.9 t\n"} {
		contents := map[string]string{"qrels": relevantAlone(2), "baseline": run(2, first), "candidate": run(2, first)}
		for want, line := range map[bool]string{true: line, false: "q1 Q0\n"} {
			contents[name] += line
			f := files(t, contents)
			if code, _, summary := gateRun(t, f); code != 1 || !strings.Contains(summary, " line 3: want ") || strings.Contains(summary, hint) != want {
				t.Errorf("%s, %q: exit %d, stderr %q", name, line, code, summary)
			}
			contents[name] = strings.TrimSuffix(contents[name], line)
		}
	}
}

// A run may be the answer of Elasticsearch or OpenSearch to an _msearch, saved with
// the queries in the order they were sent, before the answers or after them (D115).
// testdata holds the
// answers of Elasticsearch 9.2.0 to three searches: in msearch.json the second
// finds nothing, and in msearch-failed.json it does not parse and the third
// names an index that is not there. The engine calls a search a success that
// found only what some of the shards hold, and with such a serving run a worse
// candidate passes, so that is an error too. The counts of _shards are those of
// OpenSearch 2.19.3 and Elasticsearch 8.18.0 for four shards. Both count one that
// is skipped, as it can hold no result, as successful. Where one is not assigned,
// OpenSearch has none failed (D114).
func TestAnswerToAnMsearch(t *testing.T) {
	read := func(name string) string {
		b, err := os.ReadFile(filepath.Join("testdata", name))
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	whole, failed := read("msearch.json"), read("msearch-failed.json")
	var hits struct {
		Responses []struct {
			Hits struct {
				Hits []struct {
					ID    string  `json:"_id"`
					Score float64 `json:"_score"`
				}
			}
		}
	}
	if err := json.Unmarshal([]byte(whole), &hits); err != nil {
		t.Fatal(err)
	}
	// The same run in TREC's form, whose queries stand in the order sent.
	trec, sent := "", []string{"q9", "q1", "q5"}
	for i, r := range hits.Responses {
		for j, h := range r.Hits.Hits {
			trec += fmt.Sprintf("%s Q0 %s %d %v t\n", sent[i], h.ID, j+1, h.Score)
		}
	}
	trec += "q1 Q0 none 1 0 none\n"
	top := hits.Responses[0].Hits.Hits[0].ID
	const shards = `"_shards":{"total":1,"successful":1,"skipped":0,"failed":0}`
	skipped := strings.Replace(whole, shards, `"_shards":{"total":4,"successful":4,"skipped":3,"failed":0}`, 1)
	skipped = strings.Replace(skipped, shards, `"_shards":{"total":4,"successful":4,"skipped":4,"failed":0}`, 1)
	saved := map[string]string{"three": `{"q9": "espresso", "q1": "submarine", "q5": "water coffee"}`, "two": `{"q9": "espresso", "q1": "submarine"}`, "twice": `{"q9": "", "q1": "", "q9": ""}`, "list": `{"q9":["espresso"]}`}
	with := func(queries, answer string) string { return `{"queries": ` + saved[queries] + ", " + answer[1:] }
	f := files(t, map[string]string{"qrels": "q9 0 " + top + " 1\nq1 0 x 1\nq5 0 x 1\n", "baseline": trec, "candidate": "", "twice": saved["twice"], "list": saved["list"]})
	for name, text := range map[string]string{"before": with("three", skipped), "after": strings.TrimSuffix(strings.TrimSpace(skipped), "}") + `, "queries": ` + saved["three"] + "}"} {
		if err := os.WriteFile(f["candidate"], []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		code, rep, summary := gateRun(t, f)
		if code != 3 || rep.Baseline != 1.0/3 || rep.Candidate != 1.0/3 || rep.Unjudged.Baseline != rep.Unjudged.Candidate || !slices.Equal(rep.MissingCandidate, []string{"q1"}) || len(strings.Split(trec, "\n")) != 5 {
			t.Errorf("the queries %s: exit %d, %+v\n%s", name, code, rep, summary)
		}
	}
	second := func(old, new string) string { // in the last answer
		i := strings.LastIndex(whole, old)
		if i < 0 {
			t.Fatalf("msearch.json has no %s", old)
		}
		return whole[:i] + new + whole[i+len(old):]
	}
	const part = "query q5 has only a part of its results, as it timed out or not every shard answered: send it again once they all do\n"
	const filtered = "the answer for query q5 lacks timed_out or the total of _shards, which say whether it is whole: save it without a filter\n"
	const unnamed = "the run file is the answer to an _msearch, which names no query; record it again with a script that saves the queries that it sends, in their order, {\"queries\": {\"q1\": \"text of the query\"}, \"responses\": [...]}, in Python json.dump({\"queries\": queries, **answer}, f); do not add them to this answer, since the list may have changed after it\n"
	const cluster = "query q5 has only a part of its results, as a cluster was skipped or failed: send it again\n"
	for _, c := range []struct{ name, text, queries, want string }{
		{"a failed search", failed, "three", "query q1 failed: Failed to parse query [coffee (hot]\n"},
		{"timed out", second(`"timed_out":false`, `"timed_out":true`), "three", part},
		{"a shard not assigned, OpenSearch", second(shards, `"_shards":{"total":4,"successful":3,"skipped":0,"failed":0}`), "three", part},
		{"a shard not assigned, Elasticsearch", second(shards, `"_shards":{"total":4,"successful":3,"skipped":0,"failed":1,"failures":[{"shard":1,"index":"multi","node":null,"reason":{"type":"no_shard_available_action_exception","reason":null}}]}`), "three", part},
		{"a shard not assigned and others skipped, OpenSearch", second(shards, `"_shards":{"total":4,"successful":3,"skipped":2,"failed":0}`), "three", part},
		{"a shard not assigned and others skipped, Elasticsearch", second(shards, `"_shards":{"total":4,"successful":3,"skipped":2,"failed":1}`), "three", part},
		{"saved without _shards", second(shards+",", ""), "three", filtered},
		{"saved with failed alone", second(shards, `"_shards":{"failed":0}`), "three", filtered},
		{"saved without timed_out", second(`"timed_out":false,`, ""), "three", filtered},
		{"a document twice", second(`"_id":"4983"`, `"_id":"d3"`), "three", "document d3 listed twice for query q5\n"},
		{"a number for an ID", second(`"_id":"4983"`, `"_id":4983`), "three", "query q5 has a document whose _id is 4983; write it as text, as the engine does, such as \"_id\": \"4983\"\n"},
		{"no ID", second(`"_id":"4983",`, ``), "three", "query q5 has a document whose _id is missing; write it as text, as the engine does, such as \"_id\": \"4983\"\n"},
		{"a cluster skipped", second(`"status":200`, `"_clusters":{"total":2,"successful":1,"skipped":1,"running":0,"partial":0,"failed":0},"status":200`), "three", cluster},
		{"a cluster in part", second(`"status":200`, `"_clusters":{"total":2,"successful":1,"skipped":0,"running":0,"partial":1,"failed":0},"status":200`), "three", cluster},
		{"a cluster failed", second(`"status":200`, `"_clusters":{"total":2,"successful":1,"skipped":0,"running":0,"partial":0,"failed":1},"status":200`), "three", cluster},
		{"refused as a whole", `{"error":{"root_cause":[{"type":"illegal_argument_exception","reason":"key [size] is not supported in the metadata section"}],"type":"illegal_argument_exception","reason":"key [size] is not supported in the metadata section"},"status":400}`, "three",
			"the run file is the answer to an _msearch that failed: key [size] is not supported in the metadata section\n"},
		// The last line of an error is what a pull request's page shows.
		{"refused with a line end in the reason", `{"error":{"root_cause":[{"type":"illegal_argument_exception","reason":"The msearch request must be terminated by a newline [\n]"}],"type":"illegal_argument_exception","reason":"The msearch request must be terminated by a newline [\n]"},"status":400}`, "three",
			"the run file is the answer to an _msearch that failed: The msearch request must be terminated by a newline [ ]\n"},
		{"a search failed with line ends in the reason", strings.ReplaceAll(failed, "Failed to parse query [coffee (hot]", `Failed to parse\r\nquery\n[coffee (hot]`), "three", "query q1 failed: Failed to parse query [coffee (hot]\n"},
		{"sorted by a field alone", regexp.MustCompile(`"_score":[0-9.]+`).ReplaceAllString(whole, `"_score":null`), "three", "query q9, document " + top + ": the score is null, as with sort by a field alone; add \"track_scores\": true to each search and send them again\n"},
		{"no hits", second(`"hits":{`, `"hit":{`), "three", ""},
		{"no scores", second(`"_score":`, `"_scor":`), "three", ""},
		{"no queries", whole, "", unnamed},
		{"the queries under another name", `{"query": ` + saved["three"] + ", " + whole[1:], "", unnamed},
		{"a text for a score", `{"q9": ` + saved["three"] + "}", "", "query q9, document q9: the score \"espresso\" cannot be read as a number; write a point before the decimals and nothing between the digits, as in 1234.5\n"},
		{"the queries as a list", `{"queries": ["espresso", "submarine", "water coffee"], ` + whole[1:], "", "the queries file is JSON of another form, with [ at \"\"; write it as {\"q1\": \"text of the query\"}\n"},
		{"two of the queries", whole, "two", "the run file answers 3 searches and holds 2 queries; save the queries that were sent with it, in their order\n"},
		{"a query twice", whole, "twice", "duplicate object member name \"q9\" within \"/queries\"\n"},
		{"a query without a text", whole, "list", "query q9 has no text; write the file as {\"q1\": \"text of the query\"}\n"},
	} {
		if c.queries != "" {
			c.text = with(c.queries, c.text)
		}
		if err := os.WriteFile(f["candidate"], []byte(c.text), 0o644); err != nil {
			t.Fatal(err)
		}
		if code, _, summary := gateRun(t, f); code != 1 || !strings.HasPrefix(summary, "gate: "+f["candidate"]+": ") || !strings.HasSuffix(summary, c.want) {
			t.Errorf("%s: exit %d, stderr %q, want %q", c.name, code, summary, c.want)
		}
	}
	for name, want := range map[string]string{"twice": `duplicate object member name "q9"`, "list": `query q9 has no text; write the file as {"q1": "text of the query"}`} {
		if code, _, summary := gateRun(t, f, "-queries", f[name]); code != 1 || !strings.HasPrefix(summary, "gate: "+f[name]+": ") || !strings.Contains(summary, want) {
			t.Errorf("-queries %s: exit %d, stderr %q, want %q", name, code, summary, want)
		}
	}
}

// The answers of an _msearch whose queries were saved in another order hold
// what the qrels list for other queries. More than 85% of the answers with a
// document that the qrels list make that an error, if they are 3 or more: of 20,
// 18 do and 17 do not. A tie is the query's own, and neither an answer without
// such a document counts nor one below the first 10. A run that names its queries
// is not checked (D104).
func TestAnswersInAnotherOrder(t *testing.T) {
	// answers gives query i of n the documents that of(i) names.
	answers := func(n int, of func(i int) string) (msearch, named string) {
		var a, r, q []string
		for i := 1; i <= n; i++ {
			var hits, docs []string
			for j, d := range strings.Fields(of(i)) {
				hits = append(hits, fmt.Sprintf(`{"_id": %q, "_score": %d}`, d, 100-j))
				docs = append(docs, fmt.Sprintf("%q: %d", d, 100-j))
			}
			a = append(a, `{"timed_out": false, "_shards": {"total": 1, "successful": 1}, "hits": {"hits": [`+strings.Join(hits, ", ")+`]}}`)
			r = append(r, fmt.Sprintf(`"q%d": {%s}`, i, strings.Join(docs, ", ")))
			q = append(q, fmt.Sprintf(`"q%d": ""`, i))
		}
		return `{"queries": {` + strings.Join(q, ", ") + `}, "responses": [` + strings.Join(a, ", ") + "]}", "{" + strings.Join(r, ", ") + "}"
	}
	// The first k queries get the answer of the next one, and the last of these the
	// first one's.
	moved := func(k int, more string) func(i int) string {
		return func(i int) string {
			if i > k {
				return fmt.Sprintf("r%d", i)
			}
			return fmt.Sprintf("r%d", i%k+1) + more
		}
	}
	const nine = " x1 x2 x3 x4 x5 x6 x7 x8 x9"
	inOrder := func(i int) string { return fmt.Sprintf("r%d", i) }
	for name, c := range map[string]struct {
		n      int
		of     func(i int) string
		counts string
	}{
		"18 of 20": {20, moved(18, ""), "18 of 20"},
		"17 of 20": {20, moved(17, ""), ""},
		"3 of 3":   {3, moved(3, ""), "3 of 3"},
		"2 of 2":   {2, func(i int) string { return fmt.Sprintf("r%[1]d s%[1]d r%[2]d", 3-i, i) }, ""},
		"in order": {20, inOrder, ""},
		"a tie":    {20, func(i int) string { return fmt.Sprintf("r%d r%d", i%20+1, i) }, ""},
		"a tie with its own of grade 0 and below": {20, func(i int) string { return fmt.Sprintf("r%d z%d", i%20+1, i) }, ""},
		"nothing judged for 2 of 20":              {20, func(i int) string { return map[bool]string{true: "x1", false: moved(18, "")(i)}[i > 18] }, "18 of 18"},
		"its own at rank 11":                      {20, func(i int) string { return moved(20, "")(i) + nine + fmt.Sprintf(" r%d", i) }, "20 of 20"},
		"another's at rank 11": {20, func(i int) string {
			return fmt.Sprintf("r%d", i) + nine + fmt.Sprintf(" r%d r%d", i%20+1, (i+1)%20+1)
		}, ""},
	} {
		msearch, named := answers(c.n, c.of)
		_, serving := answers(c.n, inOrder)
		judged := relevantAlone(c.n) + strings.ReplaceAll(relevantAlone(c.n), " r", " s")
		for i := 1; i <= c.n; i++ {
			judged += fmt.Sprintf("q%d 0 z%d %d\n", i, i, -(i % 2))
		}
		f := files(t, map[string]string{"qrels": judged, "baseline": serving, "candidate": msearch, "named": named})
		code, _, summary := gateRun(t, f)
		if c.counts == "" && code == 1 || c.counts != "" && (code != 1 || !strings.HasPrefix(summary, "gate: "+f["candidate"]+": "+c.counts+" answers hold more documents that the qrels list for another query than for their own: either its queries stand in another order than they were sent, or ")) {
			t.Errorf("%s: exit %d, want %q\n%s", name, code, c.counts, summary)
		}
		f["candidate"] = f["named"]
		if _, _, summary := gateRun(t, f); strings.Contains(summary, " answers hold more ") {
			t.Errorf("%s, with its query IDs: %s", name, summary)
		}
	}
}

// The answer to an _msearch holds the texts of its queries, which the report shows
// without -queries. A text that two files have otherwise is an error that names
// both, where the qrels judge the query. A list of queries that changed
// after the serving run was recorded is the error for a query that it lacks, where
// each answer went to a neighbour's query (D115).
func TestQueriesSavedWithAnMsearch(t *testing.T) {
	msearch := func(queries string, tops ...string) string {
		var a []string
		for _, d := range tops {
			a = append(a, fmt.Sprintf(`{"timed_out": false, "_shards": {"total": 1, "successful": 1}, "hits": {"hits": [{"_id": %q, "_score": 1}]}}`, d))
		}
		return `{"queries": {` + queries + `}, "responses": [` + strings.Join(a, ", ") + "]}"
	}
	serving := msearch(`"q1": "red shoes", "q2": "tea", "q3": "lamp"`, "r1", "r2", "r3")
	for name, c := range map[string]struct{ candidate, queries, want string }{
		"the same texts":        {msearch(`"q1": "red shoes", "q2": "tea"`, "x", "r2"), `{"q2": "tea"}`, `gate: q1 "red shoes": relevant documents that fell: `},
		"another text":          {msearch(`"q1": "red shoes", "q2": "green tea"`, "x", "r2"), "", `gate: query q2 is "tea" in BASE and "green tea" in CAND: its text changed after one of the two was written; record each run that has the old text again, or, if the candidate rewrites queries, save the text that the user typed in both` + "\n"},
		"another, not judged":   {msearch(`"q1": "red shoes", "q2": "tea", "q3": "lamps"`, "x", "r2", "r3"), "", `gate: q1 "red shoes": relevant documents that fell: `},
		"another in -queries":   {"q1 Q0 x 1 1 t\nq2 Q0 r2 1 1 t\n", `{"q1": "shoes"}`, `gate: query q1 is "shoes" in TEXT and "red shoes" in BASE: `},
		"one out and one added": {msearch(`"q1": "red shoes", "q3": "lamp", "q4": "rug"`, "r1", "r3", "r4"), "", "gate: BASE lacks 1 queries of the qrels that CAND holds: q4 \"rug\"; "},
	} {
		f := files(t, map[string]string{"qrels": "q1 0 r1 1\nq2 0 r2 1\nq4 0 r4 1\n", "baseline": serving, "candidate": c.candidate, "queries": c.queries})
		var extra []string
		if c.queries != "" {
			extra = []string{"-queries", f["queries"]}
		}
		_, _, summary := gateRun(t, f, extra...)
		if want := strings.NewReplacer("BASE", f["baseline"], "CAND", f["candidate"], "TEXT", f["queries"]).Replace(c.want); !strings.Contains(summary, want) {
			t.Errorf("%s: want %q\n%s", name, want, summary)
		}
	}
}

// Without the answers of an _msearch, "queries" is the ID of a query, as any other.
func TestQueryNamedQueries(t *testing.T) {
	f := files(t, map[string]string{"qrels": `{"queries": {"a": 1, "b": 1}, "q2": {"a": 1}}`, "baseline": `{"queries": {"a": 2, "b": "1"}, "q2": {"a": 1}}`, "candidate": `{"q2": {"a": 1}, "queries": {}}`})
	if _, rep, summary := gateRun(t, f); rep.Baseline != 1 || rep.Candidate != 0.5 || !slices.Equal(rep.MissingCandidate, []string{"queries"}) || !strings.Contains(summary, "gate: 1 queries without a result in the candidate run, scored 0: queries\n") || strings.Contains(summary, "missing from") {
		t.Errorf("%+v\n%s", rep, summary)
	}
}

// Two files that each start with a UTF-8 byte order mark, joined as cat
// joins them, are an error on the line where the second starts, which names
// the file: the mark would join that line's query ID, and in a run the
// line's document would drop out of its query without a word.
func TestFilesJoinedWithTheirByteOrderMarks(t *testing.T) {
	contents := map[string]string{"qrels": qrels(4), "baseline": run(4, first), "candidate": run(4, except(3, 2))}
	for name, kind := range map[string]string{"qrels": "qrels", "candidate": "run"} {
		lines := strings.SplitAfter(contents[name], "\n")
		f := files(t, contents)
		if err := os.WriteFile(f[name], []byte("\ufeff"+strings.Join(lines[:3], "")+"\ufeff"+strings.Join(lines[3:], "")), 0o644); err != nil {
			t.Fatal(err)
		}
		code, _, summary := gateRun(t, f)
		if want := fmt.Sprintf("gate: %s: %s line 4: a UTF-8 byte order mark starts the line, as where two files that each start with one are joined\n", f[name], kind); code != 1 || summary != want {
			t.Errorf("%s: exit %d, stderr %q, want %q", name, code, summary, want)
		}
	}
}

// Four builds of the serving index whose most drops between two of them, in
// either order, are 3, from b2 to b3:
//
//	     q1   q2   q3   q4
//	b1  0.5  0.5    1    1
//	b2    1    1    1    1
//	b3  0.5  0.5  0.5    1
//	b4  0.5    1    1  0.5
//
// A candidate with 3 drops from b1 passes, one with 4 fails unless
// -max-drops allows more. The means are 0.75, 1, 0.625 and 0.75, so the most
// negative change in the mean is also from b2 to b3.
func TestRebuildFloor(t *testing.T) {
	rank := func(at3 ...int) func(int) int {
		return func(i int) int {
			if slices.Contains(at3, i) {
				return 3
			}
			return 1
		}
	}
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": run(4, rank(1, 2)), "b2": run(4, rank()), "b3": run(4, rank(1, 2, 3)), "b4": run(4, rank(1, 4)),
		"candidate": run(4, func(i int) int { return [5]int{0, 3, 11, 3, 3}[i] }),
		"worse":     run(4, func(i int) int { return [5]int{0, 11, 11, 3, 3}[i] })})
	rebuilds := []string{"-baseline", f["b2"], "-baseline", f["b3"], "-baseline", f["b4"], "-max-loss", "1", "-max-drops", "0"}
	four := append(slices.Clone(rebuilds[:len(rebuilds)-1]), "4")
	want := floor{WorseByDrop: 3, From: f["b2"], To: f["b3"], Change: -0.375, ChangeFrom: f["b2"], ChangeTo: f["b3"]}

	code, rep, summary := gateRun(t, f, rebuilds...)
	if code != 3 || rep.WorseByDrop != 3 || rep.RebuildFloor == nil || *rep.RebuildFloor != want || rep.MaxDrops != 0 {
		t.Fatalf("3 drops: exit %d, floor %+v, report %+v", code, rep.RebuildFloor, rep)
	}
	if line := fmt.Sprintf("gate: rebuild floor 3 queries worse by at least 0.5, from %s to %s\n", f["b2"], f["b3"]); !strings.Contains(summary, line) {
		t.Fatalf("summary:\n%s", summary)
	}

	f["candidate"] = f["worse"]
	code, rep, summary = gateRun(t, f, rebuilds...)
	if code != 2 || rep.WorseByDrop != 4 || *rep.RebuildFloor != want || len(rep.Failures) != 1 {
		t.Fatalf("4 drops: exit %d, report %+v", code, rep)
	}
	if !strings.Contains(summary, "gate: fail: searches that got much worse: 4, more than the rebuild floor 3; each lost at least 0.5 on nDCG@10's scale from 0 to 1\n") {
		t.Fatalf("summary:\n%s", summary)
	}
	if code, _, _ := gateRun(t, f, four...); code != 3 {
		t.Fatalf("4 drops, -max-drops 4: exit %d", code)
	}
}

// Without -max-drops, the queries worse by at least -drop fail a candidate
// when they significantly outnumber those better by as much, one-sided exact
// sign test at 0.025: 6 against none give p = 1/64 and 5 against none 1/32,
// and 5 against 0 or 0 against 6 pass. The report says which rule was used,
// and max_drops is -1, which no -max-drops can be.
func TestSignTestOfTheLargeDrops(t *testing.T) {
	for _, c := range []struct {
		drops, gains int
		p            float64
		fail         bool
	}{{0, 0, 1, false}, {5, 0, 1. / 32, false}, {6, 0, 1. / 64, true}, {0, 6, 1, false}, {3, 3, 42. / 64, false},
		{8, 1, 10. / 512, true}, {7, 1, 9. / 256, false}, {16, 3, 1160. / 524288, true}, {3, 16, 1 - 191./524288, false}} {
		rank := func(from, to int) func(int) int {
			return func(i int) int {
				switch {
				case i <= c.drops:
					return from
				case i <= c.drops+c.gains:
					return to
				}
				return 1
			}
		}
		f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(20, rank(1, 3)), "candidate": run(20, rank(3, 1))})
		code, rep, summary := gateRun(t, f, "-max-loss", "1")
		if code != map[bool]int{false: 0, true: 2}[c.fail] || rep.WorseByDrop != c.drops || rep.BetterByDrop != c.gains ||
			math.Abs(rep.SignTestP-c.p) > 1e-12 || rep.DropRule != "sign-test" || rep.MaxDrops != -1 {
			t.Errorf("%d against %d: exit %d, report %+v", c.drops, c.gains, code, rep)
		}
		side := "above"
		if c.fail {
			side = "at most"
		}
		if want := fmt.Sprintf("gate: sign test of the %d queries worse by at least 0.5 against the %d better by as much: p %.3g, %s 0.025\n", c.drops, c.gains, c.p, side); !strings.Contains(summary, want) {
			t.Errorf("summary:\n%s\nwant %q", summary, want)
		}
		if want := fmt.Sprintf("gate: fail: searches that got much worse: %d, against %d that got much better; each lost or gained at least 0.5 on nDCG@10's scale from 0 to 1 (sign test, p %.3g, at most 0.025)\n", c.drops, c.gains, c.p); strings.Contains(summary, want) != c.fail {
			t.Errorf("summary:\n%s\nfail %v, line %q", summary, c.fail, want)
		}
	}
}

// With runs of rebuilds and without -max-drops, the candidate fails only when
// its large drops are also more than the rebuild floor, so a rebuild never
// fails where the floor alone passed it: against a floor of 6, from the
// serving run to the rebuild, 6 drops against no gain pass and 7 fail.
func TestSignTestWithinTheRebuildFloor(t *testing.T) {
	low := func(n int) string {
		return run(20, func(i int) int { return 1 + 2*max(0, min(1, n+1-i)) })
	}
	f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(20, first), "rebuild": low(6), "candidate": low(6), "worse": low(7)})
	code, rep, summary := gateRun(t, f, "-baseline", f["rebuild"], "-max-loss", "1")
	if code != 0 || rep.WorseByDrop != 6 || rep.RebuildFloor.WorseByDrop != 6 || !strings.Contains(summary, "p 0.0156, at most 0.025, but within the rebuild floor 6\n") {
		t.Errorf("6 drops: exit %d, report %+v\n%s", code, rep, summary)
	}
	f["candidate"] = f["worse"]
	code, rep, summary = gateRun(t, f, "-baseline", f["rebuild"], "-max-loss", "1")
	if code != 2 || len(rep.Failures) != 1 || !strings.Contains(summary, "gate: fail: searches that got much worse: 7, against 0 that got much better, and more than the rebuild floor 6; each lost or gained at least 0.5 on nDCG@10's scale from 0 to 1 (sign test, p 0.00781, at most 0.025)\n") {
		t.Errorf("7 drops: exit %d, report %+v\n%s", code, rep, summary)
	}
	f["candidate"] = files(t, map[string]string{"c": low(3)})["c"]
	if code, _, summary = gateRun(t, f, "-baseline", f["rebuild"], "-max-loss", "1"); code != 0 || !strings.Contains(summary, "p 0.125, above 0.025\n") {
		t.Errorf("3 drops: exit %d\n%s", code, summary)
	}
}

// Without -max-drops, a candidate that lacks a query that scored at least
// -drop in the first baseline fails, however few they are, as a run cut short
// does: a missing query is no change of ranking for the sign test to weigh.
// The rebuild floor does not cover it, and a query that scored less, here q8
// at rank 4, 0.4307, is not counted. With -max-drops the count alone judges.
func TestCandidateLackingQueriesOfTheBaseline(t *testing.T) {
	cut := func(from int) string {
		return run(20, func(i int) int {
			if i >= from {
				return 0
			}
			return 1
		})
	}
	for _, c := range []struct {
		from int
		want string
	}{{20, "searches that the candidate's run lacks, with good results in the baseline's: 1, q20; each scored at least 0.5 on nDCG@10's scale from 0 to 1; run them again if they were left out or the search failed; only where it ran and found nothing, write the line \"q20 Q0 none 1 0 none\", or \"q20\": {} in JSON, which scores 0"},
		{14, "searches that the candidate's run lacks, with good results in the baseline's: 7, q14, q15, q16, q17, q18 and 2 more; each scored at least 0.5 on nDCG@10's scale from 0 to 1; run them again if they were left out or the search failed; only where it ran and found nothing, write the line \"q14 Q0 none 1 0 none\", or \"q14\": {} in JSON, which scores 0"}} {
		f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(20, first), "rebuild": run(20, func(i int) int { return 1 + 2*min(1, i/11) }), "candidate": cut(c.from)})
		for _, extra := range [][]string{nil, {"-baseline", f["rebuild"]}} {
			code, rep, summary := gateRun(t, f, append(extra, "-max-loss", "1")...)
			if code != 2 || !slices.Contains(rep.Failures, c.want) || !strings.Contains(summary, "gate: fail: "+c.want+"\n") {
				t.Errorf("from q%d, %v: exit %d\n%s", c.from, extra, code, summary)
			}
		}
		if code, _, summary := gateRun(t, f, "-max-loss", "1", "-max-drops", "7"); code != 0 {
			t.Errorf("from q%d, -max-drops 7: exit %d\n%s", c.from, code, summary)
		}
	}
	f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(20, except(8, 4)), "candidate": run(20, except(8, 0))})
	if code, _, summary := gateRun(t, f, "-max-loss", "1"); code != 0 {
		t.Errorf("q8 at 0.4307: exit %d\n%s", code, summary)
	}
}

// -max-drops reads the numbers the other flags read, octal, hexadecimal and
// with underscores, and a value that is no number is an error.
func TestMaxDropsReadsNumbersAsTheOtherFlags(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(2), "baseline": run(2, first), "candidate": run(2, first)})
	for v, want := range map[string]int{"0": 0, "010": 8, "0x5": 5, "1_0": 10} {
		if code, rep, summary := gateRun(t, f, "-max-drops", v); code != 3 || rep.MaxDrops != want {
			t.Errorf("-max-drops %s: exit %d, max_drops %d, want %d\n%s", v, code, rep.MaxDrops, want, summary)
		}
	}
	for _, v := range []string{"x", "", "1.5"} {
		if code, _, summary := gateRun(t, f, "-max-drops", v); code != 1 || !strings.Contains(summary, "max-drops") {
			t.Errorf("-max-drops %q: exit %d\n%s", v, code, summary)
		}
	}
}

// neverRun is what the error of a run that lacks queries says to do before it
// gives the line of no result, which would score a query that production was
// never run on 0 there and favour the candidate (D090).
const neverRun = "as when they are new to the qrels or its run was cut short, run it on them and add the results; only for a query that it was run on and found nothing for, write the line "

// A rebuild run that lacks a query the serving run holds is an error, since
// its 0 would raise the floor; a query missing from every run is not.
func TestRebuildMissingAQuery(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(7), "baseline": run(7, first), "candidate": run(7, first),
		"b2": run(7, except(3, 0)), "b3": run(7, func(i int) int { return min(i/7, 1) })})
	code, _, summary := gateRun(t, f, "-baseline", f["b2"])
	if want := fmt.Sprintf("gate: %s lacks 1 queries of the qrels that %s holds: q3; if the rebuild was never run on them, %s\"q3 Q0 none 1 0 none\", or \"q3\": {} in JSON, which scores it 0\n", f["b2"], f["baseline"], neverRun); code != 1 || summary != want {
		t.Fatalf("exit %d, stderr %q, want %q", code, summary, want)
	}
	code, _, summary = gateRun(t, f, "-baseline", f["b3"])
	if want := fmt.Sprintf("gate: %s lacks 6 queries of the qrels that %s holds: q1, q2, q3, q4, q5 and 1 more; if the rebuild was never run on them, %s\"q1 Q0 none 1 0 none\", or \"q1\": {} in JSON, which scores it 0\n", f["b3"], f["baseline"], neverRun); code != 1 || summary != want {
		t.Fatalf("exit %d, stderr %q, want %q", code, summary, want)
	}

	f = files(t, map[string]string{"qrels": qrels(7), "baseline": run(7, except(4, 0)), "candidate": run(7, except(4, 0)), "b2": run(7, except(4, 0))})
	code, rep, _ := gateRun(t, f, "-baseline", f["b2"])
	if code != 0 || rep.RebuildFloor == nil || rep.RebuildFloor.WorseByDrop != 0 || len(rep.MissingBaseline) != 1 || rep.MissingBaseline[0] != "q4" {
		t.Fatalf("q4 missing from both: exit %d, report %+v", code, rep)
	}
}

// The line "q20 Q0 none 1 0 none" says that the engine found nothing for q20
// (D087). Without the line the candidate's run lacks q20 and fails; with it q20
// scores 0, as with results that are not relevant, and the verdict names it (D112).
// The line of any other document is an answer, and so are results that start
// with a document "none", and "none" alone where the qrels judge a document of
// that ID for some query. In the serving run the line
// holds the query, which the candidate finds, and scores it 0.
func TestLineOfNoResult(t *testing.T) {
	lost := run(20, except(20, 0))
	f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(20, first), "candidate": lost})
	const says = "; the candidate found nothing for 1 queries that scored above 0 in the baseline run: q20\n"
	if code, rep, summary := gateRun(t, f); code != 2 || !slices.Equal(rep.MissingCandidate, []string{"q20"}) || strings.Contains(summary, "found nothing for") {
		t.Errorf("without the line: exit %d\n%s", code, summary)
	}
	judged := files(t, map[string]string{"q": qrels(20) + "q1 0 none 0\n"})["q"]
	for _, c := range []struct {
		doc, qrels string
		none       bool
	}{{"none", f["qrels"], true}, {"u1", f["qrels"], false}, {"none 1 9 t\nq20 Q0 u1", f["qrels"], false}, {"none", judged, false}} {
		if err := os.WriteFile(f["candidate"], []byte(lost+"q20 Q0 "+c.doc+" 1 0 none\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		code, rep, summary := gateRun(t, map[string]string{"qrels": c.qrels, "baseline": f["baseline"], "candidate": f["candidate"]})
		if code != 3 || c.none != strings.HasSuffix(summary, says) || c.none != slices.Equal(rep.MissingCandidate, []string{"q20"}) {
			t.Errorf("%s: exit %d, summary\n%s", c.doc, code, summary)
		}
	}
	// A failure names them too, five at most, and leaves out those that found
	// nothing relevant before.
	none := run(12, first)
	for i := 13; i <= 20; i++ {
		none += fmt.Sprintf("q%d Q0 none 1 0 none\n", i)
	}
	f["baseline"], f["candidate"] = files(t, map[string]string{"b": run(20, except(13, 11))})["b"], files(t, map[string]string{"c": none})["c"]
	code, rep, summary := gateRun(t, f)
	if want := "; the candidate found nothing for 7 queries that scored above 0 in the baseline run: q14, q15, q16, q17, q18 and 2 more"; code != 2 || !strings.HasSuffix(summary, want+"\n") || !strings.HasSuffix(rep.Failures[len(rep.Failures)-1], want) {
		t.Errorf("a failure: exit %d\n%s", code, summary)
	}
	// A query counts here however little it scored before, as by 1 of 20 relevant
	// documents at place 10: 0.0636.
	low := strings.Replace(qrels(20), "q20 0 r20 1\n", "", 1)
	for i := 1; i <= 20; i++ {
		low += fmt.Sprintf("q20 0 %s 1\n", map[bool]string{true: "r20", false: fmt.Sprintf("s%d", i)}[i == 1])
	}
	f = files(t, map[string]string{"qrels": low, "baseline": run(20, except(20, 10)), "candidate": lost + "q20 Q0 none 1 0 none\n"})
	if _, rep, summary := gateRun(t, f); !strings.HasSuffix(summary, says) || rep.Worst[0].Baseline >= 0.1 {
		t.Errorf("a low score: %+v\n%s", rep.Worst, summary)
	}
	f = files(t, map[string]string{"qrels": qrels(20), "baseline": lost + "q20 Q0 none 1 0 none\n", "candidate": run(20, first), "neither": lost})
	if code, rep, summary := gateRun(t, f); code != 3 || rep.Better != 1 || !slices.Equal(rep.MissingBaseline, []string{"q20"}) {
		t.Errorf("in the serving run: exit %d\n%s", code, summary)
	}
	// The candidate's line for a query that the serving run lacks hides nothing.
	f["baseline"], f["candidate"] = f["neither"], f["baseline"]
	if code, _, summary := gateRun(t, f); code != 0 {
		t.Errorf("in the candidate alone: exit %d\n%s", code, summary)
	}
}

// A baseline cut short, as by a job killed before its end, lacks the
// queries of its last lines, which would score 0 and hide the candidate's
// losses: half of 20 queries fall from rank 1 to rank 2, a change of -0.1845
// that fails against the whole baseline, and of +0.1155, which passed before
// D074, against the baseline without q15 to q20.
func TestBaselineLackingQueriesOfTheCandidate(t *testing.T) {
	cand := run(20, func(i int) int { return 1 + i%2 })
	f := files(t, map[string]string{"qrels": qrels(20), "baseline": run(20, first), "candidate": cand,
		"cut": run(20, func(i int) int { return min(1, max(0, 15-i)) })})
	if code, rep, _ := gateRun(t, f); code != 2 || fmt.Sprintf("%+.4f", rep.Change) != "-0.1845" {
		t.Fatalf("whole baseline: exit %d, change %+.4f", code, rep.Change)
	}
	f["baseline"] = f["cut"]
	code, _, summary := gateRun(t, f)
	if want := fmt.Sprintf("gate: %s lacks 6 queries of the qrels that %s holds: q15, q16, q17, q18, q19 and 1 more; if production was never run on them, %s\"q15 Q0 none 1 0 none\", or \"q15\": {} in JSON, which scores it 0\n", f["cut"], f["candidate"], neverRun); code != 1 || summary != want {
		t.Fatalf("baseline cut short: exit %d, stderr %q, want %q", code, summary, want)
	}
}

// A query of the qrels with no relevant document scores 0 in every run, so
// a baseline that lacks it hides nothing: neither the serving run nor a
// rebuild's run is an error for lacking it.
func TestBaselineLackingAQueryWithNoRelevantDocument(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(4) + "q5 0 r5 0\n", "baseline": run(4, first), "candidate": run(5, first)})
	if code, rep, summary := gateRun(t, f); code != 3 || !slices.Equal(rep.MissingBaseline, []string{"q5"}) {
		t.Fatalf("serving run: exit %d, report %+v\n%s", code, rep, summary)
	}
	f["baseline"], f["candidate"] = f["candidate"], f["baseline"]
	if code, rep, summary := gateRun(t, f, "-baseline", f["candidate"]); code != 3 || rep.RebuildFloor == nil {
		t.Fatalf("rebuild's run: exit %d, report %+v\n%s", code, rep, summary)
	}
}

// Runs whose document IDs carry a prefix the qrels' lack score 0 on every
// query, as do runs whose query IDs lack the qrels' prefix: the gate cannot
// compare them and says why.
func TestRunsThatMatchNoJudgment(t *testing.T) {
	docs := strings.ReplaceAll(run(4, first), " Q0 ", " Q0 doc-")
	qids := strings.ReplaceAll("\n"+run(4, first), "\nq", "\n")[1:]
	for name, c := range map[string]struct {
		baseline, candidate, want string
	}{
		"document IDs":             {docs, docs, "no query's top 10 holds a document the qrels judge: either its document IDs are not the qrels', or it found no judged document for any query; for query q1 it has doc-r1 where the qrels have r1\n"},
		"query IDs":                {qids, qids, "shares no query ID with the qrels, which has 1 where the qrels have q1\n"},
		"candidate's query IDs":    {run(4, first), qids, "shares no query ID with the qrels"},
		"baseline's query IDs":     {qids, run(4, first), "shares no query ID with the qrels"},
		"baseline's document IDs":  {docs, run(4, first), "no query's top 10 holds a document the qrels judge"},
		"candidate's document IDs": {run(4, first), docs, "no query's top 10 holds a document the qrels judge"},
	} {
		f := files(t, map[string]string{"qrels": qrels(4), "baseline": c.baseline, "candidate": c.candidate})
		if code, _, summary := gateRun(t, f); code != 1 || !strings.Contains(summary, c.want) {
			t.Errorf("%s: exit %d, stderr %q", name, code, summary)
		}
	}
}

// renamed is a qrels or run file with each query ID q<i> as id gives it.
func renamed(file string, id func(i int) string) string {
	return regexp.MustCompile(`(?m)^q\d+`).ReplaceAllStringFunc(file, func(q string) string {
		i, err := strconv.Atoi(q[1:])
		if err != nil {
			panic(err) // the expression matches digits alone
		}
		return id(i)
	})
}

// A run that holds a query of the qrels under the same number written in
// another way is an error, however few such queries there are, and the error
// shows the two side by side (D086): both runs lack those queries, which would
// score 0 in both.
func TestQueryIDsWrittenAsNumbers(t *testing.T) {
	id := func(format string) func(int) string { return func(i int) string { return fmt.Sprintf(format, i) } }
	one := func(i int) string { return map[bool]string{true: "07", false: strconv.Itoa(i)}[i == 7] }
	for name, c := range map[string]struct {
		qrels, runs func(int) string
		want        string
	}{
		"no leading zeros":  {id("%03d"), id("%d"), "99 of the qrels' queries in another way, such as 1 where the qrels have 001: "},
		"leading zeros":     {id("%d"), id("%03d"), "99 of the qrels' queries in another way, such as 001 where the qrels have 1: "},
		"a point and 0":     {id("%d"), id("%d.0"), "100 of the qrels' queries in another way, such as 1.0 where the qrels have 1: "},
		"one leading zero":  {id("%d"), one, "1 of the qrels' queries in another way, such as 07 where the qrels have 7: "},
		"both, from floats": {id("%03d"), id("%d.0"), "100 of the qrels' queries in another way, such as 1.0 where the qrels have 001: "},
	} {
		good, bad := renamed(run(100, first), c.qrels), renamed(run(100, first), c.runs)
		for _, runs := range [][2]string{{bad, bad}, {bad, good}, {good, bad}} {
			f := files(t, map[string]string{"qrels": renamed(qrels(100), c.qrels), "baseline": runs[0], "candidate": runs[1]})
			wayOut := fmt.Sprintf("; if both are queries of yours, run %[1]s too, or, if it was run and found nothing, write the line \"%[1]s Q0 none 1 0 none\", or \"%[1]s\": {} in JSON, into the run\n", strings.Trim(c.want[strings.Index(c.want, "have ")+5:], ": "))
			if code, _, summary := gateRun(t, f); code != 1 || !strings.Contains(summary, " writes the IDs of "+c.want) || !strings.HasSuffix(summary, wayOut) {
				t.Errorf("%s: exit %d, stderr %q, want %q and %q", name, code, summary, c.want, wayOut)
			}
		}
	}
}

// A run's ID that the qrels hold too is no other form of one of theirs: the
// qrels judge the queries 1 and 001, and the runs hold the first alone. Where
// the qrels judge 001 alone, the runs' 1 is an error until they say that 001 has
// no result, as the error does.
func TestQueryIDsThatDifferInTheirZeros(t *testing.T) {
	f := files(t, map[string]string{"qrels": "1 0 d1 1\n001 0 d2 1\n2 0 d3 1\n", "baseline": "1 Q0 d1 1 1 t\n2 Q0 d3 1 1 t\n", "candidate": "1 Q0 d1 1 1 t\n2 Q0 d3 1 1 t\n"})
	if code, rep, summary := gateRun(t, f); code != 3 || !slices.Equal(rep.MissingCandidate, []string{"001"}) {
		t.Fatalf("exit %d\n%s", code, summary)
	}
	lone := "1 Q0 d1 1 1 t\n2 Q0 d3 1 1 t\n"
	f = files(t, map[string]string{"qrels": "001 0 d2 1\n2 0 d3 1\n", "baseline": lone, "candidate": lone})
	if code, _, summary := gateRun(t, f); code != 1 {
		t.Fatalf("1 for 001: exit %d\n%s", code, summary)
	}
	lone += "001 Q0 none 1 0 none\n"
	f = files(t, map[string]string{"qrels": "001 0 d2 1\n2 0 d3 1\n", "baseline": lone, "candidate": lone})
	if code, _, summary := gateRun(t, f); code != 3 {
		t.Fatalf("with the line of no result: exit %d\n%s", code, summary)
	}
}

// A run that holds 3 judged documents under the same number written in
// another way, each for the query that judges it, is an error (D086), whether
// the run or the qrels lost the zeros. Two such documents are none, and
// neither are more in a catalog that holds both 012 and 12: the run holds one
// of the judged ones as the qrels write it, here for a query that does not
// judge it, or each of them beside its other form, or another judged document
// whose ID starts with a zero, or the qrels judge one of the other forms. The
// queries q1 to q9 judge the documents 011 to 019 and q10 to q20 judge x10 to
// x20; of two documents, q3 to q9 judge x3 to x9 too.
func TestDocumentIDsWrittenAsNumbers(t *testing.T) {
	doc := func(zero string, last int) func(int) string {
		return func(i int) string {
			return fmt.Sprintf(map[bool]string{true: zero + "1%d", false: "x%d"}[i <= last], i)
		}
	}
	file := func(line string, doc func(int) string) string {
		var b strings.Builder
		for i := 1; i <= 20; i++ {
			fmt.Fprintf(&b, line, i, doc(i))
		}
		return b.String()
	}
	judge, found := "q%d 0 %s 1\n", "q%d Q0 %s 1 9 t\n"
	short, long := file(found, doc("", 9)), file(found, doc("0", 9))
	for name, c := range map[string]struct{ qrels, baseline, candidate, want string }{
		"both runs lost the zeros":     {file(judge, doc("0", 9)), short, short, "9 of the qrels' judged documents in another way, such as 11 where the qrels have 011: "},
		"the candidate lost the zeros": {file(judge, doc("0", 9)), long, short, "9 of the qrels' judged documents in another way, such as 11 where the qrels have 011: "},
		"the qrels lost the zeros":     {file(judge, doc("", 9)), long, long, "9 of the qrels' judged documents in another way, such as 011 where the qrels have 11: "},
		"three documents":              {file(judge, doc("0", 3)), file(found, doc("0", 3)), file(found, doc("", 3)), "3 of the qrels' judged documents in another way, such as 11 where the qrels have 011: "},
		"two documents":                {file(judge, doc("0", 2)), file(found, doc("0", 2)), file(found, doc("", 2)), ""},
		"one as written":               {file(judge, doc("0", 9)), long, short + "q20 Q0 013 2 8 t\n", ""},
		"each beside its other form":   {file(judge, doc("0", 9)), long, short + strings.ReplaceAll(strings.Join(strings.SplitAfter(long, "\n")[:9], ""), " 1 9 t", " 2 8 t"), ""},
		"both forms in the run":        {file(judge, doc("", 9)), short, short + strings.ReplaceAll(strings.Join(strings.SplitAfter(long, "\n")[:9], ""), " 1 9 t", " 2 8 t"), ""},
		"the other form judged":        {file(judge, doc("0", 9)) + "q20 0 13 0\n", short, short, ""},
		"judged for the same query":    {file(judge, doc("0", 9)) + "q3 0 13 0\n", short, short, ""},
		"another as written":           {file(judge, doc("0", 9)) + "q20 0 077 0\n", long, short + "q20 Q0 077 2 8 t\n", ""},
	} {
		f := files(t, map[string]string{"qrels": c.qrels, "baseline": c.baseline, "candidate": c.candidate})
		code, _, summary := gateRun(t, f, "-max-drops", "20", "-max-loss", "1")
		if c.want == "" && code != 0 || c.want != "" && (code != 1 || !strings.Contains(summary, " writes the IDs of "+c.want) || !strings.Contains(summary, "; if both are documents of yours, judge ")) {
			t.Errorf("%s: exit %d, want %q\n%s", name, code, c.want, summary)
		}
	}
}

// Runs that both lack more than half of the queries with a relevant document
// and hold others are an error that shows one ID of each (D086). Runs that
// lack 8% of them, as an engine finds nothing for, among queries nobody
// judged, are compared, and so are runs of part of the qrels' queries that
// hold no other, or of which one holds others. Queries with no relevant
// document do not count. Each run below holds the queries 1 to 100 of the
// qrels, the ones from from on under an ID the qrels lack, or not at all.
func TestQueriesThatNeitherRunHolds(t *testing.T) {
	other := func(from int) string {
		return renamed(run(100, first), func(i int) string {
			if i >= from {
				return fmt.Sprintf("query-%d", i)
			}
			return fmt.Sprintf("q%d", i)
		})
	}
	unjudged := strings.ReplaceAll(run(500, first), "q", "log")
	for name, c := range map[string]struct {
		baseline, candidate string
		code                int
	}{
		"51 under other IDs":                        {other(50), other(50), 1},
		"50 under other IDs":                        {other(51), other(51), 0},
		"51 in the candidate alone":                 {run(100, first), other(50), 2},
		"51 there, and others in both":              {run(100, first) + unjudged, other(50), 2},
		"8 with no result, among 500 nobody judged": {run(100, ranks(93, 100, 0, 1)) + unjudged, run(100, ranks(93, 100, 0, 1)) + unjudged, 0},
		"a run of 30 queries":                       {run(100, ranks(31, 100, 0, 1)), run(100, ranks(31, 100, 0, 1)), 0},
		"others in the serving run alone":           {other(50), run(100, ranks(50, 100, 0, 1)), 0},
		"others in the candidate alone":             {run(100, ranks(50, 100, 0, 1)), other(50), 0},
	} {
		f := files(t, map[string]string{"qrels": qrels(100) + strings.ReplaceAll(strings.ReplaceAll(qrels(10), " 1\n", " 0\n"), "q", "none-relevant-"), "baseline": c.baseline, "candidate": c.candidate})
		code, _, summary := gateRun(t, f)
		want := fmt.Sprintf("gate: %s and %s lack 51 of the 100 queries with a relevant document and hold others, such as query-100 where the qrels have q100; ", f["baseline"], f["candidate"])
		if code != c.code || strings.HasPrefix(summary, want) != (code == 1) {
			t.Errorf("%s: exit %d, want %d, stderr %q", name, code, c.code, summary)
		}
	}
}

// A candidate that finds nothing for any query, and writes for each the line
// of an unjudged document that docs/GATE.md asks for, matches no judgment
// either, and the error names both causes.
func TestCandidateThatFindsNothingJudged(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(3), "baseline": run(3, first),
		"candidate": "q1 Q0 none 1 0 none\nq2 Q0 none 1 0 none\nq3 Q0 none 1 0 none\n", "must": "q1\n"})
	code, _, summary := gateRun(t, f, "-must", f["must"])
	if want := fmt.Sprintf("gate: %s: no query's top 10 holds a document the qrels judge: either its document IDs are not the qrels', or it found no judged document for any query\n", f["candidate"]); code != 1 || summary != want {
		t.Fatalf("exit %d, stderr %q, want %q", code, summary, want)
	}
}

// -k below 1, -worst and -max-drops below 0, -drop outside (0, 1] are errors, not a pass or a failed
// candidate, and found before any file is read, as on files that do not
// exist.
func TestFlagsOutOfRange(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(2), "baseline": run(2, first), "candidate": run(2, except(2, 3))})
	dir := t.TempDir()
	absent := map[string]string{"qrels": filepath.Join(dir, "qrels"), "baseline": filepath.Join(dir, "baseline"), "candidate": filepath.Join(dir, "candidate")}
	for _, flags := range [][]string{{"-k", "0"}, {"-k", "-1"}, {"-worst", "-1"}, {"-max-drops", "-1"},
		{"-drop", "0"}, {"-drop", "-0.5"}, {"-drop", "1.01"}, {"-drop", "NaN"}, {"-drop", "Inf"}} {
		for _, g := range []map[string]string{f, absent} {
			if code, _, summary := gateRun(t, g, flags...); code != 1 || !strings.HasPrefix(summary, "gate: "+flags[0]+" ") {
				t.Errorf("%v: exit %d, stderr %q", flags, code, summary)
			}
		}
	}
}

// A shell glob such as -baseline rebuild-*.run passes the runs after the
// first as arguments of no flag, which the gate left out: an error naming
// the first of them, found before any file is read, as on files that do not
// exist.
func TestUnexpectedArguments(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(2), "baseline": run(2, first), "b2": run(2, first), "b3": run(2, first), "candidate": run(2, first)})
	dir := t.TempDir()
	absent := map[string]string{"qrels": filepath.Join(dir, "qrels"), "baseline": filepath.Join(dir, "baseline"), "b2": filepath.Join(dir, "b2"), "b3": filepath.Join(dir, "b3"), "candidate": filepath.Join(dir, "candidate")}
	for _, g := range []map[string]string{f, absent} {
		for _, args := range [][]string{
			{"-qrels", g["qrels"], "-candidate", g["candidate"], "-baseline", g["baseline"], g["b2"], g["b3"]},
			{"-qrels", g["qrels"], "-baseline", g["baseline"], g["b2"], g["b3"], "-candidate", g["candidate"]},
		} {
			var stdout, stderr bytes.Buffer
			want := "gate: unexpected argument " + g["b2"] + "; give each run its own flag, as in -baseline serving.run -baseline rebuild-1.run\n"
			if code := gate(args, &stdout, &stderr); code != 1 || stderr.String() != want {
				t.Errorf("%v: exit %d, stderr %q, want %q", args, code, stderr.String(), want)
			}
		}
	}
}

// -version prints the version of CHANGELOG.md's newest section that has one,
// and the commit from the module's version that the go command wrote into the
// binary, and exits 0; with an argument of no flag it is an error, as without
// -version. README.md and docs/GATE.md install that version.
func TestVersion(t *testing.T) {
	newest := regexp.MustCompile(`(?m)^## (gate-v\S+) - `).FindSubmatch(document(t, "CHANGELOG.md"))
	if newest == nil || string(newest[1]) != version {
		t.Errorf("version is %s, CHANGELOG.md's newest section %q", version, newest)
	}
	for path, names := range map[string]string{"README.md": "(?:cmd/gate|sHyanorn/retrieval-lab)@([^\\s`]+)", "docs/GATE.md": "(?:cmd/gate|sHyanorn/retrieval-lab)@([^\\s`]+)", "action.yml": `version=(\S+)`} {
		installs := regexp.MustCompile(names).FindAllSubmatch(document(t, path), -1)
		if len(installs) == 0 {
			t.Errorf("%s does not install the gate", path)
		}
		for _, m := range installs {
			if string(m[1]) != version {
				t.Errorf("%s installs %s, want %s", path, m[1], version)
			}
		}
	}
	info, ok := debug.ReadBuildInfo()
	if !ok {
		t.Fatal("no build information")
	}
	var stdout, stderr bytes.Buffer
	if want := version + ", commit " + commit(info.Main.Version) + "\n"; gate([]string{"-version"}, &stdout, &stderr) != 0 || stdout.String() != want || stderr.Len() != 0 {
		t.Fatalf("stdout %q, stderr %q, want %q", stdout.String(), stderr.String(), want)
	}
	stdout.Reset()
	want := "gate: unexpected argument extra; give each run its own flag, as in -baseline serving.run -baseline rebuild-1.run\n"
	if code := gate([]string{"-version", "extra"}, &stdout, &stderr); code != 1 || stdout.Len() != 0 || stderr.String() != want {
		t.Fatalf("-version extra: exit %d, stdout %q, stderr %q, want %q", code, stdout.String(), stderr.String(), want)
	}
	for module, want := range map[string]string{"v0.0.0-20261222150022-c89354eda056": "c89354eda056", "v0.0.0-20261222150022-c89354eda056+dirty": "c89354eda056+dirty", "(devel)": "unknown", "": "unknown"} {
		if got := commit(module); got != want {
			t.Errorf("commit(%q) = %q, want %q", module, got, want)
		}
	}
}

func TestHelpStatesTheExitStatus(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := gate([]string{"-h"}, &stdout, &stderr); code != 0 {
		t.Fatalf("exit %d", code)
	}
	for _, want := range []string{"Exit status: 0 when the candidate passes, 1 on an error such as a wrong or unreadable input, 2 when the candidate fails, 3 when the queries cannot tell.",
		"Judge 100 queries or more", "(default 5%)"} {
		if !strings.Contains(stderr.String(), want) {
			t.Fatalf("stderr:\n%s\nwant %q", stderr.String(), want)
		}
	}
}

// ways is the way out that the errors on ranks against scores share.
const ways = "the gate orders a run by score. If users see the order of the ranks, as after a reranker, write minus the rank as the score. Write 0 as the rank only if users see the order of the scores, and list the documents in that order"

// A run whose score rises with the rank in most queries, as a distance does,
// is scored by trec_eval's rule in reverse: an error that says how to fix it.
func TestScoresRisingWithTheRank(t *testing.T) {
	// q<i>'s relevant document at rank 1 with distance 0.1, an unjudged one
	// at rank 2 with 0.2; up to rising of the queries written so.
	distances := func(n, rising int) string {
		var b strings.Builder
		for i := 1; i <= n; i++ {
			s1, s2 := 0.9, 0.8
			if i <= rising {
				s1, s2 = 0.1, 0.2
			}
			fmt.Fprintf(&b, "q%d Q0 r%d 1 %g t\nq%d Q0 u%d 2 %g t\n", i, i, s1, i, i, s2)
		}
		return b.String()
	}
	f := files(t, map[string]string{"qrels": qrels(4), "baseline": distances(4, 4), "candidate": distances(4, 4)})
	code, _, summary := gateRun(t, f)
	if want := fmt.Sprintf("gate: %s: the score rises with the rank in 4 of its 4 queries, as a distance does; for a distance, write the negated distance; %s\n", f["baseline"], ways); code != 1 || summary != want {
		t.Fatalf("exit %d, stderr %q, want %q", code, summary, want)
	}
	f = files(t, map[string]string{"qrels": qrels(4), "baseline": distances(4, 0), "candidate": distances(4, 3)})
	if code, _, summary := gateRun(t, f, "-max-loss", "1", "-max-drops", "4"); code != 1 || !strings.Contains(summary, "rises with the rank in 3 of its 4 queries") {
		t.Fatalf("candidate: exit %d, stderr %q", code, summary)
	}
	// Without ranks, which one query would be enough to contradict (D135).
	f = files(t, map[string]string{"qrels": qrels(4), "baseline": distances(4, 0), "candidate": asJSON(distances(4, 2))})
	if code, _, summary := gateRun(t, f, "-max-loss", "1", "-max-drops", "4"); code != 3 {
		t.Fatalf("2 of 4 rising: exit %d, stderr %q", code, summary)
	}
}

// The checks of a run's order count over the run's own queries: a candidate
// that holds 3 of the qrels' 8 queries, written as distances or with the
// same score on every line, is an error, though 3 is not more than half of 8.
func TestRunHoldingPartOfTheQrels(t *testing.T) {
	for name, scores := range map[string][2]float64{"distances": {0.1, 0.2}, "same score": {1, 1}} {
		var b strings.Builder
		for i := 1; i <= 3; i++ {
			fmt.Fprintf(&b, "q%d Q0 r%d 1 %g t\nq%d Q0 u%d 2 %g t\n", i, i, scores[0], i, i, scores[1])
		}
		f := files(t, map[string]string{"qrels": qrels(8), "baseline": run(8, first), "candidate": b.String()})
		if code, _, summary := gateRun(t, f); code != 1 || !strings.HasPrefix(summary, "gate: "+f["candidate"]+": ") || !strings.Contains(summary, " 3 of its 3 queries") {
			t.Errorf("%s: exit %d, stderr %q", name, code, summary)
		}
	}
}

// A run of distances is an error whatever its rank column holds: the same
// rank on every line, as a tool that writes 0 or 1 gives, lines out of rank
// order, or ranks that are no integers. Lines of equal rank are taken in file
// order, and so is a query whose ranks are not all integers. Each line below
// is written for q1 to q4 with the three scores given, distances rising down
// the file or scores falling, and the run of scores passes.
func TestDistancesWhateverTheRanks(t *testing.T) {
	for name, lines := range map[string]string{
		"every rank 0":            "q%[1]d Q0 r%[1]d 0 %[2]g t\nq%[1]d Q0 u%[1]d 0 %[3]g t\n",
		"every rank 1":            "q%[1]d Q0 r%[1]d 1 %[2]g t\nq%[1]d Q0 u%[1]d 1 %[3]g t\n",
		"lines out of rank order": "q%[1]d Q0 u%[1]d 2 %[3]g t\nq%[1]d Q0 r%[1]d 1 %[2]g t\n",
		"ranks no integers":       "q%[1]d Q0 r%[1]d 1.0 %[2]g t\nq%[1]d Q0 u%[1]d 2.0 %[3]g t\n",
		"one rank no integer":     "q%[1]d Q0 r%[1]d 1 %[2]g t\nq%[1]d Q0 u%[1]d 2 %[3]g t\nq%[1]d Q0 v%[1]d - %[4]g t\n",
	} {
		written := func(scores ...any) string {
			var b strings.Builder
			for i := 1; i <= 4; i++ {
				fmt.Fprintf(&b, lines, append([]any{i}, scores...)...)
			}
			return b.String()
		}
		f := files(t, map[string]string{"qrels": qrels(4), "baseline": written(0.1, 0.2, 0.3), "candidate": run(4, first), "scores": written(0.9, 0.8, 0.7)})
		code, _, summary := gateRun(t, f)
		if want := fmt.Sprintf("gate: %s: the score rises with the rank in 4 of its 4 queries, as a distance does; for a distance, write the negated distance; %s\n", f["baseline"], ways); code != 1 || summary != want {
			t.Errorf("%s, distances: exit %d, stderr %q, want %q", name, code, summary, want)
		}
		f["baseline"] = f["scores"]
		if code, _, summary := gateRun(t, f); code != 3 {
			t.Errorf("%s, scores: exit %d\n%s", name, code, summary)
		}
	}
}

// A run of scores whose lines are out of score order passes whatever its
// rank column holds: a query taken in file order, its ranks all equal or not
// all integers, rises only if no score falls down the file. Each query below
// starts with its lowest score and ends with its highest, as a run shuffled
// within each query can, and its relevant document has the top score.
func TestScoresOutOfOrderWhateverTheRanks(t *testing.T) {
	for name, rank := range map[string]func(j int) string{
		"every rank 0":      func(int) string { return "0" },
		"ranks no integers": func(j int) string { return fmt.Sprintf("%d.5", j) },
	} {
		var b strings.Builder
		for i := 1; i <= 4; i++ {
			for j, doc := range []string{"u", "r", "v", "w"} {
				fmt.Fprintf(&b, "q%d Q0 %s%d %s %g t\n", i, doc, i, rank(j+1), [4]float64{0.1, 0.9, 0.5, 0.7}[j])
			}
		}
		f := files(t, map[string]string{"qrels": qrels(4), "baseline": b.String(), "candidate": run(4, first)})
		if code, rep, summary := gateRun(t, f); code != 3 || rep.Baseline != 1 {
			t.Errorf("%s: exit %d, baseline %v\n%s", name, code, rep.Baseline, summary)
		}
	}
}

// A run whose lines all have the same score in more than half of its
// queries, its order in the rank column alone, is an error that says to
// write a score that falls with the rank: the gate, like trec_eval, orders
// a run by score and puts the unjudged z<i> above r<i> when their scores tie.
// The same score on every line with a single rank, as a run of ties ranked 0
// gives, holds no order the gate could miss.
func TestOrderInTheRankColumnAlone(t *testing.T) {
	// q1 to q4 list r<i> and z<i> with the ranks given; the first tied queries
	// give both lines the score 1 and the others 2 and 1.
	judged := qrels(4)
	for i := 1; i <= 4; i++ {
		judged += fmt.Sprintf("q%[1]d 0 z%[1]d 0\n", i)
	}
	written := func(tied int, rank1, rank2 string) string {
		var b strings.Builder
		for i := 1; i <= 4; i++ {
			s1 := 2
			if i <= tied {
				s1 = 1
			}
			fmt.Fprintf(&b, "q%d Q0 r%d %s %d t\nq%d Q0 z%d %s 1 t\n", i, i, rank1, s1, i, i, rank2)
		}
		return b.String()
	}
	want := func(path string, n int) string {
		return fmt.Sprintf("gate: %s: in %d of its 4 queries every line has the same score and the order is in the rank column, or in a JSON file's own order, alone; the gate, like trec_eval, orders a run by score, so write a score that falls with the rank, such as the negated rank\n", path, n)
	}
	f := files(t, map[string]string{"qrels": judged, "baseline": written(0, "1", "2"), "candidate": written(4, "1", "2")})
	if code, _, summary := gateRun(t, f); code != 1 || summary != want(f["candidate"], 4) {
		t.Errorf("candidate tied: exit %d, stderr %q, want %q", code, summary, want(f["candidate"], 4))
	}
	f["baseline"] = f["candidate"]
	if code, _, summary := gateRun(t, f); code != 1 || summary != want(f["baseline"], 4) {
		t.Errorf("both tied: exit %d, stderr %q, want %q", code, summary, want(f["baseline"], 4))
	}
	f = files(t, map[string]string{"qrels": judged, "baseline": written(0, "1", "2"), "candidate": written(3, "1", "2")})
	if code, _, summary := gateRun(t, f, "-max-loss", "1"); code != 1 || summary != want(f["candidate"], 3) {
		t.Errorf("3 of 4 tied: exit %d, stderr %q, want %q", code, summary, want(f["candidate"], 3))
	}
	f = files(t, map[string]string{"qrels": judged, "baseline": written(0, "1", "2"), "candidate": written(2, "1", "2")})
	if code, _, summary := gateRun(t, f, "-max-loss", "1"); code != 3 {
		t.Errorf("2 of 4 tied: exit %d\n%s", code, summary)
	}
	f = files(t, map[string]string{"qrels": judged, "baseline": written(0, "1", "2"), "candidate": written(4, "0", "0")})
	if code, rep, summary := gateRun(t, f); code != 2 || rep.Candidate >= 1 {
		t.Errorf("tied, every rank 0: exit %d, candidate %v\n%s", code, rep.Candidate, summary)
	}
	// Ranks written 1.0 and 2.0, as a table whose rank column became
	// floating point gives, are ranks as 1 and 2 are; 1.5 and - are none.
	for _, ranks := range [][2]string{{"1.0", "2.0"}, {"1", "2.0"}} {
		f = files(t, map[string]string{"qrels": judged, "baseline": written(0, "1", "2"), "candidate": written(4, ranks[0], ranks[1])})
		if code, _, summary := gateRun(t, f); code != 1 || summary != want(f["candidate"], 4) {
			t.Errorf("tied, ranks %v: exit %d, stderr %q, want %q", ranks, code, summary, want(f["candidate"], 4))
		}
	}
	for _, ranks := range [][2]string{{"0.0", "0.0"}, {"1.0", "1"}, {"1.0", "1.5"}, {"1.0", "-"}} {
		f = files(t, map[string]string{"qrels": judged, "baseline": written(0, "1", "2"), "candidate": written(4, ranks[0], ranks[1])})
		if code, _, summary := gateRun(t, f); code != 2 {
			t.Errorf("tied, ranks %v: exit %d\n%s", ranks, code, summary)
		}
	}
	// The ranks of every line count, not the last one's alone: with three
	// lines, 1, 2, 1 hold an order, and with x or - on any line there is none.
	for ranks, tied := range map[[3]string]bool{{"1", "2", "1"}: true, {"1", "1", "2"}: true, {"x", "2", "3"}: false, {"1", "-", "2"}: false, {"1", "2", "-"}: false} {
		var b strings.Builder
		for i := 1; i <= 4; i++ {
			fmt.Fprintf(&b, "q%[1]d Q0 r%[1]d %[2]s 1 t\nq%[1]d Q0 u%[1]d %[3]s 1 t\nq%[1]d Q0 v%[1]d %[4]s 1 t\n", i, ranks[0], ranks[1], ranks[2])
		}
		f = files(t, map[string]string{"qrels": judged, "baseline": written(0, "1", "2"), "candidate": b.String()})
		if code, _, summary := gateRun(t, f); (code == 1) != tied || tied && summary != want(f["candidate"], 4) {
			t.Errorf("three lines tied, ranks %v: exit %d, stderr %q", ranks, code, summary)
		}
	}
}

// Three builds of the serving index, by query of 40 with its relevant
// document at rank 2 in place of rank 1, a loss of 0.369 that is no large
// drop:
//
//	serving   q1 to q8
//	b2        q1 to q16
//	b3        q1 to q4
//
// The lowest change in the mean between two builds is from b3 to b2,
// 12 × 0.369 / 40 = 0.1107. A rebuild with q1 to q14 at rank 2 is
// significantly worse than the serving run, by 0.0554, and passes; a
// candidate with every query at rank 2 is worse by 0.2953 and fails.
func TestRebuildFloorOfTheMean(t *testing.T) {
	at2 := func(last int) string { return run(40, func(i int) int { return 1 + min(1, max(0, last+1-i)) }) }
	f := files(t, map[string]string{"qrels": qrels(40), "baseline": at2(8), "b2": at2(16), "b3": at2(4), "candidate": at2(14), "worse": at2(40)})
	rebuilds := []string{"-baseline", f["b2"], "-baseline", f["b3"]}

	code, rep, summary := gateRun(t, f, rebuilds...)
	if code != 0 || rep.Interval[1] >= 0 || rep.WorseByDrop != 0 || rep.RebuildFloor == nil ||
		fmt.Sprintf("%.4f %s %s", rep.RebuildFloor.Change, rep.RebuildFloor.ChangeFrom, rep.RebuildFloor.ChangeTo) != fmt.Sprintf("-0.1107 %s %s", f["b3"], f["b2"]) {
		t.Fatalf("rebuild: exit %d, floor %+v, report %+v\n%s", code, rep.RebuildFloor, rep, summary)
	}
	if line := fmt.Sprintf("gate: rebuild floor change in the mean -0.1107, from %s to %s\n", f["b3"], f["b2"]); !strings.Contains(summary, line) {
		t.Fatalf("summary:\n%s", summary)
	}
	if code, _, _ := gateRun(t, f); code != 2 {
		t.Fatalf("rebuild, one baseline: exit %d", code)
	}

	f["candidate"] = f["worse"]
	code, rep, summary = gateRun(t, f, rebuilds...)
	if code != 2 || rep.Interval[1] >= -0.1107 || len(rep.Failures) != 1 {
		t.Fatalf("worse: exit %d, report %+v", code, rep)
	}
	if want := fmt.Sprintf("gate: fail: the average search got worse: from 0.9262 to 0.6309 on nDCG@10's scale from 0 to 1, a change of -0.2953 whose 95%% interval ends at %+.4f, below -0.1107 (the rebuild floor's change)\n", rep.Interval[1]); !strings.Contains(summary, want) {
		t.Fatalf("summary:\n%s\nwant %q", summary, want)
	}
}

// BEIR's qrels, a dataset's qrels/test.tsv, a header line and three columns
// separated by tabs with CRLF line ends, read as the TREC qrels of the same
// judgments with iteration 0: the exit status, the report and the summary
// are the same.
func TestBEIRQrels(t *testing.T) {
	f := files(t, map[string]string{"qrels": "q1 0 r1 1\nq2 0 r2 2\nq2 0 u1 0\n", "beir": "query-id\tcorpus-id\tscore\r\nq1\tr1\t1\r\nq2\tr2\t2\r\nq2\tu1\t0\r\n",
		"baseline": run(2, first), "candidate": run(2, except(2, 2))})
	if code, rep, summary := gateRun(t, f, "-max-loss", "1"); code != 3 || rep.Queries != 2 || rep.Worse != 1 {
		t.Fatalf("TREC qrels: exit %d, report %+v\n%s", code, rep, summary)
	}
	gateOut := func(qrels string) string {
		var stdout, stderr bytes.Buffer
		code := gate([]string{"-qrels", qrels, "-baseline", f["baseline"], "-candidate", f["candidate"], "-max-loss", "1"}, &stdout, &stderr)
		return fmt.Sprintf("exit %d\n%s%s", code, stdout.String(), stderr.String())
	}
	if got, want := gateOut(f["beir"]), gateOut(f["qrels"]); got != want {
		t.Fatalf("BEIR's qrels: got\n%s\nwant\n%s", got, want)
	}
}

// Fifty queries, each with a relevant document r<i> and five judged not
// relevant: the baseline ranks r<i> first, and the candidate, on q0 to q29,
// ranks an unjudged document above it, as a new engine finds documents
// nobody judged. Each of those lists seven documents, one unjudged, so the
// candidate's mean share is 30 × 1/7 / 50 = 0.0857 and the baseline's 0;
// the candidate's loss is one that they may explain.
func TestUnjudgedShare(t *testing.T) {
	var qrels, base, cand strings.Builder
	for i := range 50 {
		docs := []string{fmt.Sprintf("r%d", i)}
		fmt.Fprintf(&qrels, "q%d 0 r%d 1\n", i, i)
		for j := range 5 {
			fmt.Fprintf(&qrels, "q%d 0 n%d_%d 0\n", i, i, j)
			docs = append(docs, fmt.Sprintf("n%d_%d", i, j))
		}
		for r, d := range docs {
			fmt.Fprintf(&base, "q%d Q0 %s %d %d x\n", i, d, r+1, 100-r)
		}
		if i < 30 {
			docs = append([]string{fmt.Sprintf("u%d", i)}, docs...)
		}
		for r, d := range docs {
			fmt.Fprintf(&cand, "q%d Q0 %s %d %d x\n", i, d, r+1, 100-r)
		}
	}
	f := files(t, map[string]string{"qrels": qrels.String(), "baseline": base.String(), "candidate": cand.String()})
	code, rep, summary := gateRun(t, f)
	if got := fmt.Sprintf("%.4f %.4f", rep.Unjudged.Baseline, rep.Unjudged.Candidate); code != 3 || got != "0.0000 0.0857" {
		t.Fatalf("exit %d, unjudged %s, want 0.0000 0.0857", code, got)
	}
	if want := "gate: unjudged share of the top 10: baseline 0.0000, candidate 0.0857\n"; !strings.Contains(summary, want) {
		t.Fatalf("summary:\n%s\nwant %q", summary, want)
	}
	if want := "change -0.2214 [-0.2733, -0.1695]"; !strings.Contains(summary, want) {
		t.Fatalf("summary:\n%s\nwant %q", summary, want)
	}
	// Without its unjudged documents, the candidate ranks each query as the
	// baseline does, as trec_eval -J and ir-measures' judged_only score it.
	if want := "gate: on judged documents only: nDCG@10 1.0000 to 1.0000, change +0.0000 [+0.0000, +0.0000]\n"; !strings.Contains(summary, want) || rep.JudgedOnly != (judgedOnly{1, 1, 0, [2]float64{0, 0}}) {
		t.Fatalf("judged only %+v, summary:\n%s\nwant %q", rep.JudgedOnly, summary, want)
	}
}

// The means on judged documents only equal trec_eval -J's: trec_eval v10.0,
// trec_eval -c -J -m ndcg_cut.10, prints 0.8770 for the baseline and 0.6667
// for the candidate. Left out, u1 to u10 and q1's x1, judged -1, lift r1 to
// rank 2 and r2 from rank 11 to rank 1 in the baseline; the candidate lacks
// q3.
func TestJudgedOnlyAsTrecEvalJ(t *testing.T) {
	base := "q1 Q0 u1 1 10 t\nq1 Q0 x1 2 9 t\nq1 Q0 n1 3 8 t\nq1 Q0 r1 4 7 t\n"
	for j := 1; j <= 10; j++ {
		base += fmt.Sprintf("q2 Q0 u%d %d %d t\n", j, j, 21-j)
	}
	base += "q2 Q0 r2 11 10 t\nq3 Q0 r3 1 1 t\n"
	f := files(t, map[string]string{"qrels": "q1 0 r1 2\nq1 0 n1 0\nq1 0 x1 -1\nq2 0 r2 1\nq3 0 r3 1\n", "baseline": base,
		"candidate": "q1 Q0 r1 1 5 t\nq1 Q0 u1 2 4 t\nq2 Q0 r2 1 1 t\n"})
	code, rep, summary := gateRun(t, f, "-max-drops", "1")
	if want := "gate: on judged documents only: nDCG@10 0.8770 to 0.6667, change -0.2103 "; code != 3 || !strings.Contains(summary, want) ||
		fmt.Sprintf("%.4f %.4f", rep.JudgedOnly.Baseline, rep.JudgedOnly.Candidate) != "0.8770 0.6667" {
		t.Fatalf("exit %d, judged only %+v, summary:\n%s\nwant %q", code, rep.JudgedOnly, summary, want)
	}
}

// The interval on judged documents only pairs each query's scores in the two
// runs: with every document judged, it is the interval of the change. q1 to
// q3 fall from rank 1 to rank 3 and q4 to q6 rise from rank 3 to rank 1, a
// change of -0.5 or +0.5 on each query, where pairing q1 with q6 and so on
// would give 0 on each.
func TestJudgedOnlyIntervalPairsTheQueries(t *testing.T) {
	f := files(t, map[string]string{"qrels": qrels(6), "baseline": run(6, func(i int) int { return 1 + 2*min(1, max(0, i-3)) }),
		"candidate": run(6, func(i int) int { return 3 - 2*min(1, max(0, i-3)) })})
	code, rep, summary := gateRun(t, f, "-max-drops", "3", "-max-loss", "1")
	if want := (judgedOnly{rep.Baseline, rep.Candidate, rep.Change, rep.Interval}); code != 0 || rep.JudgedOnly != want || rep.Interval[0] >= rep.Interval[1] {
		t.Fatalf("exit %d, judged only %+v, want %+v\n%s", code, rep.JudgedOnly, want, summary)
	}
}

// Qrels that judge no document relevant, every grade 0 or below, score every
// run 0 on every query: an error, as the gate could compare nothing.
func TestQrelsWithNoRelevantDocument(t *testing.T) {
	f := files(t, map[string]string{"qrels": "q1 0 r1 0\nq2 0 r2 -1\n", "baseline": run(2, first), "candidate": run(2, first)})
	code, _, summary := gateRun(t, f)
	if want := "gate: " + f["qrels"] + " judges no document relevant: no grade is above 0, so every run would score 0 on every query\n"; code != 1 || summary != want {
		t.Fatalf("exit %d, stderr %q, want %q", code, summary, want)
	}
}

// A query's share is of the documents the run lists in its top k, as
// ir-measures' Judged@k divides, and a query the run lacks is wholly
// unjudged. The candidate's q1 lists u1 and r1, a share of 1/2; q2 lists r2
// alone, 0; q3's top 10 is u1 to u10, 1; and it lacks q4, 1: a mean of
// 2.5 / 4 = 0.625. At -k 1, q1's top 1 is u1, and the mean is 3 / 4. A
// document the qrels judge below 0 is judged, as Judged@k counts it: with
// q1's u1 judged -1, q1's share is 0 and the mean at -k 10 is 2 / 4.
// A candidate that would fail gets "cannot tell" when it would not with each
// unjudged document at the average gain of the judged ones at its place in the
// serving run (D100), and the summary's last line says how many to judge. The 12
// queries below have a relevant document at rank 1 of the serving run and one of
// grade 0 at rank 2. The candidate puts new documents above the relevant one.
func TestLossFromUnjudgedDocuments(t *testing.T) {
	const n = 12
	list := func(docs func(i int) string) string {
		var b strings.Builder
		for i := 1; i <= n; i++ {
			for j, d := range strings.Fields(docs(i)) {
				fmt.Fprintf(&b, "q%02d Q0 %s %d %d t\n", i, d, j+1, 100-j)
			}
		}
		return b.String()
	}
	judged := ""
	for i := 1; i <= n; i++ {
		judged += fmt.Sprintf("q%02[1]d 0 r 1\nq%02[1]d 0 o 0\n", i)
	}
	line := func(lost, docs int, first string) string {
		return fmt.Sprintf("gate: cannot tell: the loss may come from documents that nobody has judged; the candidate's top 10 lacks %d of the 12 relevant ones in the baseline's; to_judge in the report lists %d: judge %s and gate again\n", lost, docs, first)
	}
	serving := func(int) string { return "r o" }
	found := list(func(int) string { return "new r o" })
	f := files(t, map[string]string{"qrels": judged, "baseline": list(serving), "candidate": found, "must": "q03\n", "groups": "q01\ta\nq02\ta\nq03\ta\nq04\ta\nq05\ta\nq06\ta\nq07\ta\n"})
	code, rep, summary := gateRun(t, f, "-must", f["must"], "-groups", f["groups"])
	if code != 3 || rep.Verdict != cannotTell || rep.Pass || len(rep.Failures) != 0 || rep.MoreQueries != 0 || !rep.Groups[0].Pass || len(rep.ToJudge) != n || !strings.HasSuffix(summary, line(0, n, "them")) {
		t.Errorf("a new document at rank 1: exit %d, %+v\n%s", code, rep, summary)
	}
	// Judged as the list asks, the same command passes the candidate or fails it. A
	// grade below 0 is a judgement too.
	for grade, want := range map[int]int{1: 0, 0: 2, -1: 2} {
		more := judged
		for _, u := range rep.ToJudge {
			more += fmt.Sprintf("%s 0 %s %d\n", u.QID, u.Document, 2*grade)
		}
		g := maps.Clone(f)
		g["qrels"] = files(t, map[string]string{"q": more})["q"]
		if code, rep, summary := gateRun(t, g); code != want || len(rep.ToJudge) != 0 {
			t.Errorf("the list judged %d: exit %d, want %d\n%s", grade, code, want, summary)
		}
	}
	for name, c := range map[string]struct {
		candidate string
		extra     []string
		want      string
	}{
		// At rank 2 the judged documents have the grade 0, so a new one there
		// makes up for nothing, though it would if it were relevant.
		"new documents where the serving run has no relevant one": {list(func(int) string { return "o new r" }), nil, "gate: fail: the average search got worse"},
		"a query of -must lost":                                   {list(func(i int) string { return map[bool]string{true: "new o", false: "new r o"}[i == 3] }), []string{"-must", f["must"]}, "gate: fail: searches of -must "},
		"a query without results":                                 {strings.ReplaceAll(found, "q03 ", "other "), nil, "gate: fail: searches that the candidate's run lacks, with good results in the baseline's"},
		"with -max-drops":                                         {list(func(int) string { return "new o x r" }), []string{"-max-drops", "0"}, line(0, 2*n, "them")},
		"a broken search, with documents nobody has seen":         {list(func(int) string { return "x1 x2 x3 x4" }) + "q01 Q0 o 5 1 t\n", nil, line(12, 4*n, "them")},
		"relevant documents below the top 10":                     {list(func(int) string { return "new o x3 x4 x5 x6 x7 x8 x9 x10 r" }), nil, line(12, 9*n, "them")},
		"a group that is worse":                                   {list(func(i int) string { return map[bool]string{true: "new r o", false: "r o"}[i <= 7] }), []string{"-groups", f["groups"], "-max-loss", "30%"}, line(0, 7, "them")},
	} {
		if err := os.WriteFile(f["candidate"], []byte(c.candidate), 0o644); err != nil {
			t.Fatal(err)
		}
		code, rep, summary := gateRun(t, f, c.extra...)
		if fails := strings.HasPrefix(c.want, "gate: fail"); !strings.Contains(summary, c.want) || (code == 2) != fails || fails != (len(rep.ToJudge) == 0) {
			t.Errorf("%s: exit %d, want %q\n%s", name, code, c.want, summary)
		}
	}
	for docs, first := range map[int]string{300: "them", 301: "the first 300"} {
		if got := "gate: cannot tell: " + reason(report{K: 10, known: 12, lost: 5, ToJudge: make([]unseen, docs)}) + "\n"; got != line(5, docs, first) {
			t.Errorf("%d documents: %q, want %q", docs, got, line(5, docs, first))
		}
	}
}

// Where the queries cannot tell and no rule failed, the documents that nobody has
// judged come before more queries (D116). The serving run has the relevant document
// at rank 2. The candidate has it at rank 1 for every other query and at rank 3 or
// 10 for the rest, with 1 or 8 new documents each. Judged in rounds of 300 with
// grade 0, the list gets shorter by as many until it is empty, and then the line
// asks for more queries. Where a file lists the relevant documents alone, or with
// fewer than 6 queries, there is no list.
func TestJudgedBeforeMoreQueries(t *testing.T) {
	const more = " more judged queries like these would settle it either way\n"
	for name, c := range map[string]struct {
		n, fresh int
		judged   string // the documents of the serving run that the qrels list for each query
		rounds   []int  // how many documents the list has, round by round
		last     string
	}{
		"a list for one round":     {10, 1, "r o", []int{10, 0}, more},
		"a list for two rounds":    {40, 8, "r o", []int{320, 20, 0}, more},
		"relevant documents alone": {10, 1, "r", []int{0}, more},
		"5 queries":                {5, 1, "r o", []int{0}, "gate: cannot tell: 5 queries are too few for a pass; judge 100 or more\n"},
	} {
		var judged, serving, candidate strings.Builder
		for i := 1; i <= c.n; i++ {
			for _, d := range strings.Fields(c.judged) {
				fmt.Fprintf(&judged, "q%02d 0 %s %d\n", i, d, strings.Count(d, "r"))
			}
			fmt.Fprintf(&serving, "q%02[1]d Q0 o 1 9 t\nq%02[1]d Q0 r 2 8 t\n", i)
			docs := []string{"r", "o"}
			for j := range c.fresh {
				docs = append(docs, fmt.Sprintf("new%d", j))
			}
			if i%2 == 0 {
				docs[0], docs[len(docs)-1] = docs[len(docs)-1], docs[0]
			}
			for j, d := range docs {
				fmt.Fprintf(&candidate, "q%02d Q0 %s %d %d t\n", i, d, j+1, 100-j)
			}
		}
		for round, want := range c.rounds {
			f := files(t, map[string]string{"qrels": judged.String(), "baseline": serving.String(), "candidate": candidate.String()})
			code, rep, summary := gateRun(t, f)
			last := c.last
			if want > 0 {
				last = fmt.Sprintf("the default of -max-loss); to_judge in the report lists %d documents that nobody has judged: judge %s and gate again before you add queries\n", want, map[bool]string{true: "the first 300", false: "them"}[want > 300])
			}
			if code != 3 || len(rep.ToJudge) != want || (rep.MoreQueries > 0) != (last == more) || !strings.HasSuffix(summary, last) {
				t.Errorf("%s, round %d: exit %d, %d to judge, %d more queries, want %d and %q\n%s", name, round+1, code, len(rep.ToJudge), rep.MoreQueries, want, last, summary)
				break
			}
			for _, u := range rep.ToJudge[:min(300, len(rep.ToJudge))] {
				fmt.Fprintf(&judged, "%s 0 %s 0\n", u.QID, u.Document)
			}
		}
	}
}

// Qrels that list relevant documents alone, as those made from purchases do, say
// nothing of the others. The candidate that loses the relevant document of 12 of
// 20 queries fails, though every other document in both runs is unjudged and the
// judged ones have the full grade at rank 1. So it does where a fifth of the
// serving run's top 10 and one document more are unjudged, and not where it is a
// fifth: of the 200 results, u9 and u10 of each query, and u8 of q1 (D100).
func TestQrelsOfRelevantDocumentsAlone(t *testing.T) {
	ten := func(lost int) string {
		var b strings.Builder
		for i := 1; i <= 20; i++ {
			docs := []string{fmt.Sprintf("r%d", i)}
			if i <= lost {
				docs[0] = "new"
			}
			for j := 2; j <= 10; j++ {
				docs = append(docs, fmt.Sprintf("u%d", j))
			}
			for j, d := range docs {
				fmt.Fprintf(&b, "q%d Q0 %s %d %d t\n", i, d, j+1, 100-j)
			}
		}
		return b.String()
	}
	judged := func(u8 int) string {
		q := relevantAlone(20)
		for i := 1; i <= 20; i++ {
			for j := 2; j <= 8; j++ {
				if j < 8 || i > u8 {
					q += fmt.Sprintf("q%d 0 u%d 0\n", i, j)
				}
			}
		}
		return q
	}
	for name, c := range map[string]struct {
		qrels string
		code  int
	}{"relevant alone": {relevantAlone(20), 2}, "a fifth unjudged": {judged(0), 3}, "one more unjudged": {judged(1), 2}} {
		f := files(t, map[string]string{"qrels": c.qrels, "baseline": ten(0), "candidate": ten(12)})
		if code, rep, summary := gateRun(t, f); code != c.code || (len(rep.ToJudge) > 0) != (code == 3) {
			t.Errorf("%s: exit %d, want %d\n%s", name, code, c.code, summary)
		}
	}
}

// The second comparison, with the unjudged documents at the average gain of their
// places, has the rules of the first: the groups, the rebuild floor and the
// queries without results, which keep their scores. Every document but new, new2
// and late is judged, r and s relevant.
func TestSecondComparisonHasEveryRule(t *testing.T) {
	list := func(n int, docs func(i int) string) string {
		var b strings.Builder
		for i := 1; i <= n; i++ {
			for j, d := range strings.Fields(docs(i)) {
				fmt.Fprintf(&b, "q%02d Q0 %s %d %d t\n", i, d, j+1, 100-j)
			}
		}
		return b.String()
	}
	judged := func(n int) string {
		q := ""
		for i := 1; i <= n; i++ {
			q += fmt.Sprintf("q%02[1]d 0 r 1\nq%02[1]d 0 o 0\n", i)
			for j := 2; j <= 9; j++ {
				q += fmt.Sprintf("q%02d 0 o%d 0\n", i, j)
			}
		}
		return q
	}
	const ten = "o2 o3 o4 o5 o6 o7 o8 o9"
	group := ""
	for i := 1; i <= 7; i++ {
		group += fmt.Sprintf("q%02d\ta\n", i)
	}
	twenty := judged(20)
	for i := 1; i < 20; i++ {
		twenty += fmt.Sprintf("q%02d 0 s 1\n", i)
	}
	for name, c := range map[string]struct {
		files map[string]string
		extra []string
		code  int
		want  string
	}{
		// The 7 queries of the group lose r and no unjudged document is there, while
		// the other 33 gain as much as large gains.
		"a group": {map[string]string{"qrels": judged(40), "groups": group,
			"baseline":  list(40, func(i int) string { return map[bool]string{true: "r o o2", false: "o o2 r"}[i <= 7] }),
			"candidate": list(40, func(i int) string { return map[bool]string{true: "o o2", false: "r new"}[i <= 7] })},
			[]string{"-groups", "groups"}, 2, "gate: fail: group a: "},
		// The rebuild has r at rank 2 in every query, a loss of 0.369. The candidate
		// has it there in 10, a loss that the queries prove, and at rank 3 in 2, below
		// new documents, two large drops.
		"the rebuild floor": {map[string]string{"qrels": judged(12), "rebuild": list(12, func(int) string { return "o r" }),
			"baseline":  list(12, func(int) string { return "r o" }),
			"candidate": list(12, func(i int) string { return map[bool]string{true: "new new2 r", false: "o r"}[i <= 2] })},
			[]string{"-baseline", "rebuild", "-max-drops", "0"}, 3, "to_judge in the report lists 4: "},
		// q20 scores 0.5 in the serving run and has no result in the candidate's. With
		// late, at rank 10, as good as the s of the others, it would score 0.4840.
		"a query without results": {map[string]string{"qrels": twenty,
			"baseline": list(20, func(i int) string {
				return map[bool]string{true: "o o2 r o3 o4 o5 o6 o7 o8 late", false: "r " + ten + " s"}[i == 20]
			}),
			"candidate": list(19, func(int) string { return "r " + ten + " s" })},
			nil, 2, "gate: fail: searches that the candidate's run lacks, with good results in the baseline's: 1, q20; "},
	} {
		f := files(t, c.files)
		for i, a := range c.extra {
			if p, ok := f[a]; ok {
				c.extra[i] = p
			}
		}
		if code, _, summary := gateRun(t, f, c.extra...); code != c.code || !strings.Contains(summary, c.want) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", name, code, c.code, c.want, summary)
		}
	}
}

// The list to judge goes by the better of a document's two places, then by query
// and then has the baseline's before the candidate's. It has the documents of both
// runs' top k that the qrels do not list, each once, with its place in the two.
// Each gets the average gain of the judged documents at that place of the
// baseline: 3 at rank 1, from 4 and 2, 0.5 at rank 2, from 1 and a grade of -2,
// and 0 at ranks 3 and 4, where none is judged.
func TestListToJudge(t *testing.T) {
	hits := func(docs string) []eval.Hit {
		var out []eval.Hit
		for i, d := range strings.Fields(docs) {
			out = append(out, eval.Hit{DocID: d, Score: float64(9 - i)})
		}
		return out
	}
	qrels := eval.Qrels{"q1": {"a": 4, "b": 1}, "q2": {"a": 2, "low": -2}}
	base, cand := eval.Run{"q1": hits("a b c d"), "q2": hits("a low y u")}, eval.Run{"q1": hits("z c a e"), "q2": hits("z x low v")}
	list := toJudge([]string{"q1", "q2"}, qrels, base, cand, []eval.Run{base, cand}, map[string]string{"q2": "red shoes"}, 4)
	want := []unseen{{"q1", "", "z", "", 0, 1}, {"q2", "red shoes", "z", "", 0, 1}, {"q1", "", "c", "", 3, 2}, {"q2", "red shoes", "x", "", 0, 2}, {"q2", "red shoes", "y", "", 3, 0},
		{"q1", "", "d", "", 4, 0}, {"q1", "", "e", "", 0, 4}, {"q2", "red shoes", "u", "", 4, 0}, {"q2", "red shoes", "v", "", 0, 4}}
	if !reflect.DeepEqual(list, want) {
		t.Errorf("toJudge = %v, want %v", list, want)
	}
	supposed := eval.Qrels{"q1": {"a": 4e6, "b": 1e6, "z": 3e6, "c": 5e5, "d": 0, "e": 0}, "q2": {"a": 2e6, "low": -2e6, "z": 3e6, "x": 5e5, "y": 0, "u": 0, "v": 0}}
	if got := supposing(qrels, base, list, 4); !reflect.DeepEqual(got, supposed) {
		t.Errorf("supposing = %v, want %v", got, supposed)
	}
}

func TestUnjudgedShareOfShortListsAndMissingQueries(t *testing.T) {
	cand := run(4, func(i int) int { return [5]int{0, 2, 1, 11, 0}[i] })
	f := files(t, map[string]string{"qrels": relevantAlone(4), "baseline": run(4, first), "candidate": cand, "graded": relevantAlone(4) + "q1 0 u1 -1\n"})
	for k, want := range map[string]float64{"10": 0.625, "1": 0.75} {
		if code, rep, summary := gateRun(t, f, "-k", k, "-max-drops", "4", "-max-loss", "1"); code != 3 || rep.Unjudged != (unjudged{0, want}) {
			t.Errorf("-k %s: exit %d, unjudged %+v, want candidate %v\n%s", k, code, rep.Unjudged, want, summary)
		}
	}
	f["qrels"] = f["graded"]
	if code, rep, summary := gateRun(t, f, "-max-drops", "4", "-max-loss", "1"); code != 3 || rep.Unjudged != (unjudged{0, 0.5}) {
		t.Errorf("u1 judged -1: exit %d, unjudged %+v, want candidate 0.5\n%s", code, rep.Unjudged, summary)
	}
}

// The share is of the top k that nDCG@k scores, with tied scores ranked as
// trec_eval ranks them, by document ID descending, where ir-measures ranks
// them ascending, so the two can differ when a tie crosses rank k. Here q1's
// a and b tie at 1.0: the gate's top 1 is the unjudged b, a share of 1, and
// q2's is the judged c, 0, a mean of 0.5 for both runs. ir-measures ranks a
// first in q1, so its Judged@1 is 1 and 1 − Judged@1 is 0.
func TestUnjudgedShareOfATieAtRankK(t *testing.T) {
	r := "q1 Q0 a 1 1.0 t\nq1 Q0 b 2 1.0 t\nq2 Q0 c 1 1.0 t\n"
	f := files(t, map[string]string{"qrels": "q1 0 a 1\nq2 0 c 1\n", "baseline": r, "candidate": r})
	code, rep, summary := gateRun(t, f, "-k", "1")
	if code != 3 || rep.Unjudged != (unjudged{0.5, 0.5}) || !strings.Contains(summary, "gate: unjudged share of the top 1: baseline 0.5000, candidate 0.5000\n") {
		t.Fatalf("exit %d, unjudged %+v, want 0.5 for both\n%s", code, rep.Unjudged, summary)
	}
}

// Queries taken out of the qrels are named by the summary while the runs hold
// them, whichever run does, and change no key of the report. Runs that hold
// more queries that the qrels lack than queries of the qrels were not made
// for them, and the summary leaves the line out (D092).
func TestQueriesTheQrelsLack(t *testing.T) {
	const line = "gate: %s queries of the runs are not in the qrels and do not count: %s\n"
	for _, c := range []struct {
		judged, serving, candidate int
		want                       string
	}{
		{7, 7, 7, ""},
		{7, 9, 8, fmt.Sprintf(line, "2", "q8, q9")},
		{7, 8, 9, fmt.Sprintf(line, "2", "q8, q9")},
		{7, 14, 14, fmt.Sprintf(line, "7", "q10, q11, q12, q13, q14 and 2 more")},
		{7, 15, 7, ""},
	} {
		f := files(t, map[string]string{"qrels": qrels(c.judged), "baseline": run(c.serving, first), "candidate": run(c.candidate, first)})
		_, rep, summary := gateRun(t, f)
		if rep.Queries != c.judged || strings.Contains(summary, "not in the qrels") != (c.want != "") || !strings.Contains(summary, c.want) {
			t.Errorf("%+v: summary\n%s", c, summary)
		}
	}
}

// A run is cut at the number of documents that a fifth of its queries or more have
// exactly, where no more of them have more. A search that finds 1 document for 3 of
// 10 queries is not cut at 1, nor one with uneven numbers anywhere, though 3 of its
// 30 queries have 12 by chance (D119).
func TestDepthThatARunIsCutAt(t *testing.T) {
	// numbers has the queries' numbers of documents as pairs of a number and how
	// many queries have it, and then the numbers from from to to, one query each.
	numbers := func(from, to int, pairs ...int) []int {
		var out []int
		for i := 0; i < len(pairs); i += 2 {
			out = append(out, slices.Repeat([]int{pairs[i]}, pairs[i+1])...)
		}
		for n := from; n <= to; n++ {
			out = append(out, n)
		}
		slices.Sort(out)
		return out
	}
	for name, c := range map[string]struct {
		depths []int
		want   int
	}{
		"1 for 30%, 10 for 20%":           {numbers(1, 0, 1, 30, 2, 15, 3, 12, 5, 13, 7, 10, 10, 20), 10},
		"3 to 9 for 55%, 10 for the rest": {numbers(1, 0, 3, 8, 4, 8, 5, 8, 6, 8, 7, 8, 8, 8, 9, 7, 10, 45), 10},
		"100 for one, 10 for the rest":    {numbers(1, 0, 10, 29, 100, 1), 10},
		"10 for the old, 100 for the new": {numbers(1, 0, 10, 60, 100, 40), 10},
		"uneven":                          {numbers(3, 100), 0},
		"uneven, 3 of 30 alike by chance": {numbers(1, 24, 12, 2, 30, 3, 40, 1), 0},
		"10 for each of 10 queries":       {numbers(1, 0, 10, 10), 10},
		"few, below k":                    {numbers(1, 0, 1, 12, 2, 10, 5, 8), 5},
		"10 for each of 9 queries":        {numbers(1, 0, 10, 9), 0},
	} {
		if got := cutAt(c.depths, 10); got != c.want {
			t.Errorf("%s: cut at %d, want %d", name, got, c.want)
		}
	}
}

// D119 says what scripts/gate-cuts.py counted: the pairs of runs, the errors by
// the gate's way to see a cut and by the other, and the silent wrong ones.
func TestStatedCuts(t *testing.T) {
	var uncut, cut [5]int
	for _, f := range table(t, "cuts.tsv") {
		sum := &cut
		if slices.Contains([]string{"few", "uneven", "strict"}, f[0]) {
			sum = &uncut
		}
		for i := range sum {
			sum[i] += count(t, f[2+i])
		}
	}
	doc := string(document(t, "docs/DECISIONS.md"))
	for _, want := range []string{
		fmt.Sprintf("On %d pairs of runs that nothing cut this way gives %d errors and the other %d,", uncut[0], uncut[1], uncut[2]),
		fmt.Sprintf("On %d pairs with a run cut at 10 documents", cut[0]),
		fmt.Sprintf("this way gives %d errors and leaves %d without a word", cut[1], cut[3]),
		fmt.Sprintf("The other gives %d and leaves %d\n", cut[2], cut[4]),
	} {
		if !strings.Contains(strings.ReplaceAll(doc, "\r\n", "\n"), want) {
			t.Errorf("docs/DECISIONS.md does not say %q", want)
		}
	}
}

// Runs that were saved to different depths can hold other documents in their top 10
// where scores are equal. Here every document of a query but the first has one score,
// and the relevant r has the lowest ID, so it is in the top 10 of a run with 10
// documents alone. The runs are judged again with as many documents each, in their
// own order. Another verdict is an error, and another mean with the same verdict
// leaves a line in the summary (D119). The query x has r alone in every run, so that no
// two means are 0 (D137).
func TestRunsSavedToDifferentDepths(t *testing.T) {
	const n = 20
	judged := "x 0 r 1\n"
	for i := 1; i <= n; i++ {
		judged += fmt.Sprintf("q%d 0 r 1\nq%d 0 a 0\n", i, i)
		for j := 1; j < 40; j++ {
			judged += fmt.Sprintf("q%d 0 u%02d 0\n", i, j)
		}
	}
	// saved has r at place 2 of the first with queries, and depth(i) documents.
	saved := func(with int, depth func(i int) int) string {
		var b strings.Builder
		for i := 1; i <= n; i++ {
			for place := 1; place <= depth(i); place++ {
				doc := fmt.Sprintf("u%02d", place)
				if place == 1 {
					doc = "a"
				} else if place == 2 && i <= with {
					doc = "r"
				}
				fmt.Fprintf(&b, "q%d Q0 %s %d %d t\n", i, doc, place, 2-min(place-1, 1))
			}
		}
		b.WriteString("x Q0 r 1 1 t\n")
		return b.String()
	}
	all := func(n int) func(int) int { return func(int) int { return n } }
	but := func(few, of, rest int) func(int) int { // of for the first few queries
		return func(i int) int { return map[bool]int{true: of, false: rest}[i <= few] }
	}
	few := func(most, top int) func(int) int { // most for the most part, 2 for the others and top for one
		return func(i int) int { return map[bool]int{true: top, false: but(12, most, 2)(i)}[i == n] }
	}
	turns := func(run string, n int, was, is string) string {
		return fmt.Sprintf("gate: %s is cut at %d documents a query where another run holds more, and the verdict turns on that: %q as they are, %q with the first %[2]d of each; documents with equal scores change places where a run holds more of them, so save as many in every run, or only the first %[2]d of each\n", run, n, was, is)
	}
	below := func(short string, n int, long string, most, k int, as string) string {
		return fmt.Sprintf("gate: the %s run was cut at %d documents a query, the %s run has up to %d, and -k is %d: what the %[3]s run lists below place %[2]d counts as a %[6]s; save at least %[5]d in both, or give -k %[2]d, unless the shorter is all that its search finds\n", short, n, long, most, k, as)
	}
	short := func(n, most int) string {
		return fmt.Sprintf("gate: REBUILD was cut at %d documents a query, below -k 10, and BASE has up to %d, though both are of one search: what it lacks would count as a loss that a rebuild makes and that the candidate may make too; save as many in both\n", n, most)
	}
	const moves = "gate: CAND is cut at 10 documents a query where another run holds more, which moves the scores and not the verdict; documents with equal scores change places where a run holds more of them: save as many in every run, or only the first 10 of each\n"
	for name, c := range map[string]struct {
		baseline, candidate, rebuild string
		k, code                      int
		want                         string // "" for no word on the depth
	}{
		"a worse candidate saved to 10":        {saved(n, all(30)), saved(n/2, all(10)), "", 10, 1, turns("CAND", 10, pass, fail)},
		"a better one saved to 30":             {saved(n/2, all(10)), saved(n, all(30)), "", 10, 1, turns("BASE", 10, fail, pass)},
		"11 and 10":                            {saved(n, all(11)), saved(n/2, all(10)), "", 10, 1, turns("CAND", 10, pass, fail)},
		"10 for all but one query":             {saved(n, all(30)), saved(n/2, but(1, 30, 10)), "", 10, 1, turns("CAND", 10, pass, fail)},
		"10 where the search finds more":       {saved(n, all(30)), saved(n/2, func(i int) int { return min(10, 14-i%13) }), "", 10, 1, turns("CAND", 10, pass, fail)},
		"10 for most, and 30 for the new ones": {saved(n, all(30)), saved(n/2, but(12, 10, 30)), "", 10, 1, turns("CAND", 10, pass, fail)},
		"the same search twice":                {saved(n, all(30)), saved(n, all(10)), "", 10, 0, moves},
		"no equal score that matters":          {saved(0, all(30)), saved(0, all(10)), "", 10, 0, ""},
		"uneven numbers":                       {saved(n, all(30)), saved(n/2, func(i int) int { return 10 + i - min(i, 5) }), "", 10, 0, ""},
		"10 for fewer than a fifth":            {saved(n, all(30)), saved(n/2, func(i int) int { return map[bool]int{true: 10, false: 3 + i%7}[i <= 3] }), "", 10, 0, ""},
		"one depth":                            {saved(n, all(30)), saved(n/2, all(30)), "", 10, 0, ""},
		"below -k, the baseline shorter":       {saved(n, all(10)), saved(n, all(30)), "", 25, 2, below("baseline", 10, "candidate", 30, 25, "gain")},
		"below -k, the candidate shorter":      {saved(n, all(30)), saved(n, all(8)), "", 10, 0, below("candidate", 8, "baseline", 30, 10, "loss")},
		"below -k, the longer uneven":          {saved(n, all(8)), saved(n, func(i int) int { return 9 + i }), "", 10, 2, below("baseline", 8, "candidate", 29, 10, "gain")},
		"below -k in both":                     {saved(n, all(4)), saved(n, all(8)), "", 10, 2, below("baseline", 4, "candidate", 8, 10, "gain")},
		"below -k, one depth":                  {saved(n, all(8)), saved(n, all(8)), "", 10, 0, ""},
		"a rebuild cut below -k":               {saved(n, all(30)), saved(n, all(30)), saved(n, all(8)), 10, 1, short(8, 30)},
		"a rebuild cut, the baseline uneven":   {saved(n, func(i int) int { return 20 + i }), saved(n, all(30)), saved(n, all(8)), 10, 1, short(8, 40)},
		"a rebuild cut, both below -k":         {saved(n, all(8)), saved(n, all(8)), saved(n, all(5)), 10, 1, short(5, 8)},
		"a rebuild cut at -k":                  {saved(n, all(30)), saved(n, all(30)), saved(n, all(10)), 10, 0, strings.Replace(moves, "CAND", "REBUILD", 1)},
		"a rebuild of a search that finds few": {saved(n, few(3, 7)), saved(n, few(3, 7)), saved(n, few(4, 6)), 10, 0, ""},
		"a rebuild that lacks a second find":   {saved(n, but(2, 3, 1)), saved(n, but(2, 3, 1)), saved(n, all(1)), 10, 0, ""},
	} {
		f := files(t, map[string]string{"qrels": judged, "baseline": c.baseline, "candidate": c.candidate, "rebuild": c.rebuild})
		extra := []string{"-k", strconv.Itoa(c.k)}
		if c.rebuild != "" {
			extra = append(extra, "-baseline", f["rebuild"])
		}
		code, _, summary := gateRun(t, f, extra...)
		want := strings.NewReplacer("BASE", f["baseline"], "CAND", f["candidate"], "REBUILD", f["rebuild"]).Replace(c.want)
		if code != c.code || !strings.Contains(summary, want) || want == "" && regexp.MustCompile(" (is|was) cut at ").MatchString(summary) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", name, code, c.code, want, summary)
		}
	}
}
