// Command gate compares a candidate run with a baseline run on the same
// qrels, query by query, and fails the candidate when it loses queries that
// a higher mean would hide (D066).
//
// Both runs are scored with nDCG@k as trec_eval -c scores them: a query of
// the qrels missing from a run scores 0 and is listed, and queries missing
// from the qrels are ignored. Two scores are equal when they print the same
// to four decimals, as trec_eval prints them. The JSON report goes to -out
// or stdout, and a short summary to stderr.
//
// The candidate fails when a query of -must had a relevant document in the
// baseline's top k and has none in the candidate's, when more than
// -max-drops queries are worse by at least -drop, or when the upper end of
// the 95% interval of the change in the mean is below -min-change.
//
// Exit status: 0 when the candidate passes, 2 when it fails, 1 on an error.
package main

import (
	"bufio"
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func main() {
	os.Exit(gate(os.Args[1:], os.Stdout, os.Stderr))
}

// options are the measure's depth and the fail rules.
type options struct {
	k, worst, maxDrops int
	drop, minChange    float64
}

func defaults() options {
	return options{k: 10, worst: 20, maxDrops: 0, drop: 0.5, minChange: 0}
}

// pair is one query's nDCG@k in the two runs.
type pair struct {
	QID                 string
	Baseline, Candidate float64
}

// summary holds the means of a set of queries, the change and its paired
// bootstrap 95% interval, and how many queries are better, equal and worse.
type summary struct {
	Queries     int        `json:"queries"`
	Baseline    float64    `json:"baseline"`
	Candidate   float64    `json:"candidate"`
	Change      float64    `json:"change"`
	Interval    [2]float64 `json:"interval"`
	Better      int        `json:"better"`
	Equal       int        `json:"equal"`
	Worse       int        `json:"worse"`
	WorseByDrop int        `json:"worse_by_drop"`
}

type group struct {
	Name string `json:"name"`
	summary
}

type regression struct {
	QID       string  `json:"qid"`
	Baseline  float64 `json:"baseline"`
	Candidate float64 `json:"candidate"`
	Change    float64 `json:"change"`
}

type report struct {
	K         int     `json:"k"`
	Drop      float64 `json:"drop"`
	MaxDrops  int     `json:"max_drops"`
	MinChange float64 `json:"min_change"`
	summary
	Groups           []group      `json:"groups"`
	Worst            []regression `json:"worst"`
	MissingBaseline  []string     `json:"missing_from_baseline"`
	MissingCandidate []string     `json:"missing_from_candidate"`
	MustLost         []string     `json:"must_lost"`
	Failures         []string     `json:"failures"`
	Pass             bool         `json:"pass"`
}

// gate runs the command and returns its exit status.
func gate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("gate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	opt := defaults()
	qrelsPath := fs.String("qrels", "", "TREC qrels file")
	basePath := fs.String("baseline", "", "TREC run file of the baseline")
	candPath := fs.String("candidate", "", "TREC run file of the candidate")
	groupsPath := fs.String("groups", "", "file of query ID, tab, group name per line")
	mustPath := fs.String("must", "", "file of query IDs whose top k must keep a relevant document")
	out := fs.String("out", "", "file for the JSON report (default stdout)")
	fs.IntVar(&opt.k, "k", opt.k, "depth of nDCG")
	fs.IntVar(&opt.worst, "worst", opt.worst, "number of the worst regressions to list")
	fs.Float64Var(&opt.drop, "drop", opt.drop, "a drop in nDCG@k that counts as large")
	fs.IntVar(&opt.maxDrops, "max-drops", opt.maxDrops, "most queries allowed to drop by at least -drop")
	fs.Float64Var(&opt.minChange, "min-change", opt.minChange, "lowest upper end allowed for the interval of the change")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	rep, err := check(*qrelsPath, *basePath, *candPath, *groupsPath, *mustPath, opt)
	if err == nil {
		err = write(*out, stdout, rep)
	}
	if err == nil {
		_, err = io.WriteString(stderr, summaryText(rep))
	}
	if err != nil {
		fmt.Fprintln(stderr, "gate:", err) //nolint:errcheck // the exit status reports the error
		return 1
	}
	if !rep.Pass {
		return 2
	}
	return 0
}

// check reads the inputs, scores both runs and compares them.
func check(qrelsPath, basePath, candPath, groupsPath, mustPath string, opt options) (report, error) {
	if qrelsPath == "" || basePath == "" || candPath == "" {
		return report{}, errors.New("-qrels, -baseline and -candidate are required")
	}
	qrels, err := read(qrelsPath, eval.ReadQrels)
	if err != nil {
		return report{}, err
	}
	if len(qrels) == 0 {
		return report{}, fmt.Errorf("%s holds no query", qrelsPath)
	}
	base, err := read(basePath, eval.ReadRun)
	if err != nil {
		return report{}, err
	}
	cand, err := read(candPath, eval.ReadRun)
	if err != nil {
		return report{}, err
	}
	var groups map[string][]string
	if groupsPath != "" {
		if groups, err = read(groupsPath, func(r io.Reader) (map[string][]string, error) { return readGroups(r, qrels) }); err != nil {
			return report{}, err
		}
	}
	var mustLost []string
	if mustPath != "" {
		must, err := read(mustPath, func(r io.Reader) ([]string, error) { return readMust(r, qrels) })
		if err != nil {
			return report{}, err
		}
		mustLost = lost(qrels, base, cand, must, opt.k)
	}
	var pairs []pair
	for _, qid := range slices.Sorted(maps.Keys(qrels)) {
		judged := qrels[qid]
		pairs = append(pairs, pair{qid, eval.NDCG(judged, eval.Ranked(base[qid]), opt.k), eval.NDCG(judged, eval.Ranked(cand[qid]), opt.k)})
	}
	rep := compare(pairs, groups, mustLost, opt)
	rep.MissingBaseline, rep.MissingCandidate = missing(qrels, base), missing(qrels, cand)
	return rep, nil
}

// read parses the file at path, naming it in a parse error.
func read[T any](path string, parse func(io.Reader) (T, error)) (T, error) {
	f, err := os.Open(path)
	if err != nil {
		var zero T
		return zero, err
	}
	defer f.Close() //nolint:errcheck // read-only
	v, err := parse(bufio.NewReader(f))
	if err != nil {
		return v, fmt.Errorf("%s: %w", path, err)
	}
	return v, nil
}

// readGroups reads "qid<TAB>group" lines into the query IDs of each group.
// A query may belong to several groups; every query must be in the qrels.
func readGroups(r io.Reader, qrels eval.Qrels) (map[string][]string, error) {
	groups := map[string][]string{}
	sc := bufio.NewScanner(r)
	for n := 1; sc.Scan(); n++ {
		if sc.Text() == "" {
			continue
		}
		f := strings.Split(sc.Text(), "\t")
		if len(f) != 2 {
			return nil, fmt.Errorf("groups line %d: want 2 tab-separated fields, got %d", n, len(f))
		}
		if qrels[f[0]] == nil {
			return nil, fmt.Errorf("groups line %d: query %s is not in the qrels", n, f[0])
		}
		if slices.Contains(groups[f[1]], f[0]) {
			return nil, fmt.Errorf("groups line %d: query %s listed twice in group %s", n, f[0], f[1])
		}
		groups[f[1]] = append(groups[f[1]], f[0])
	}
	return groups, sc.Err()
}

// readMust reads one query ID per line; each must have a relevant document
// in the qrels.
func readMust(r io.Reader, qrels eval.Qrels) ([]string, error) {
	var must []string
	sc := bufio.NewScanner(r)
	for n := 1; sc.Scan(); n++ {
		qid := strings.TrimSpace(sc.Text())
		if qid == "" {
			continue
		}
		if !relevant(qrels[qid]) {
			return nil, fmt.Errorf("must line %d: query %s has no relevant document in the qrels", n, qid)
		}
		must = append(must, qid)
	}
	return must, sc.Err()
}

// relevant reports whether judged holds a document of positive grade.
func relevant(judged map[string]int) bool {
	for _, g := range judged {
		if g > 0 {
			return true
		}
	}
	return false
}

// lost returns, in ID order, the queries of must whose top k holds a
// document of positive grade in base and none in cand.
func lost(qrels eval.Qrels, base, cand eval.Run, must []string, k int) []string {
	holds := func(run eval.Run, qid string) bool {
		ranked := eval.Ranked(run[qid])
		return slices.ContainsFunc(ranked[:min(k, len(ranked))], func(h eval.Hit) bool { return qrels[qid][h.DocID] > 0 })
	}
	out := []string{}
	for _, qid := range must {
		if holds(base, qid) && !holds(cand, qid) {
			out = append(out, qid)
		}
	}
	slices.Sort(out)
	return slices.Compact(out)
}

// missing returns, in ID order, the queries of qrels that run does not hold.
func missing(qrels eval.Qrels, run eval.Run) []string {
	out := []string{}
	for _, qid := range slices.Sorted(maps.Keys(qrels)) {
		if _, ok := run[qid]; !ok {
			out = append(out, qid)
		}
	}
	return out
}

// printed is a score in units of 0.0001 as "%.4f" prints it, so that
// scores and changes compare exactly at the printed precision.
func printed(v float64) int {
	n, err := strconv.Atoi(strings.Replace(strconv.FormatFloat(v, 'f', 4, 64), ".", "", 1))
	if err != nil {
		panic(err) // "%.4f" of a finite float64 always parses once its point is removed
	}
	return n
}

// summarize computes the summary of pairs, which are in query ID order.
func summarize(pairs []pair, drop float64) summary {
	s := summary{Queries: len(pairs)}
	base, cand := make([]float64, len(pairs)), make([]float64, len(pairs))
	for i, p := range pairs {
		base[i], cand[i] = p.Baseline, p.Candidate
		s.Baseline += p.Baseline
		s.Candidate += p.Candidate
		b, c := printed(p.Baseline), printed(p.Candidate)
		switch {
		case c > b:
			s.Better++
		case c == b:
			s.Equal++
		default:
			s.Worse++
			if b-c >= printed(drop) {
				s.WorseByDrop++
			}
		}
	}
	n := float64(len(pairs))
	s.Baseline, s.Candidate = s.Baseline/n, s.Candidate/n
	s.Change = s.Candidate - s.Baseline
	s.Interval[0], s.Interval[1] = eval.PairedInterval(cand, base, 10000)
	return s
}

// compare summarizes the pairs overall and by group, lists the worst
// regressions and applies the fail rules.
func compare(pairs []pair, groups map[string][]string, mustLost []string, opt options) report {
	pairs = slices.SortedFunc(slices.Values(pairs), func(a, b pair) int { return strings.Compare(a.QID, b.QID) })
	rep := report{K: opt.k, Drop: opt.drop, MaxDrops: opt.maxDrops, MinChange: opt.minChange, summary: summarize(pairs, opt.drop),
		Groups: []group{}, Worst: []regression{}, MustLost: []string{}, Failures: []string{}}
	for _, name := range slices.Sorted(maps.Keys(groups)) {
		in := groups[name]
		sub := slices.DeleteFunc(slices.Clone(pairs), func(p pair) bool { return !slices.Contains(in, p.QID) })
		rep.Groups = append(rep.Groups, group{name, summarize(sub, opt.drop)})
	}
	for _, p := range pairs {
		if printed(p.Candidate) < printed(p.Baseline) {
			rep.Worst = append(rep.Worst, regression{p.QID, p.Baseline, p.Candidate, p.Candidate - p.Baseline})
		}
	}
	slices.SortStableFunc(rep.Worst, func(a, b regression) int { return cmp.Compare(a.Change, b.Change) })
	rep.Worst = rep.Worst[:min(opt.worst, len(rep.Worst))]
	if len(mustLost) > 0 {
		rep.MustLost = mustLost
		rep.Failures = append(rep.Failures, fmt.Sprintf("%d -must queries lost every relevant document from the top %d", len(mustLost), opt.k))
	}
	if rep.WorseByDrop > opt.maxDrops {
		rep.Failures = append(rep.Failures, fmt.Sprintf("%d queries worse by at least %g, more than -max-drops %d", rep.WorseByDrop, opt.drop, opt.maxDrops))
	}
	if rep.Interval[1] < opt.minChange {
		rep.Failures = append(rep.Failures, fmt.Sprintf("the interval's upper end %+.4f is below -min-change %g", rep.Interval[1], opt.minChange))
	}
	rep.Pass = len(rep.Failures) == 0
	return rep
}

// write writes the report as JSON to path, or to stdout if path is empty.
func write(path string, stdout io.Writer, rep report) error {
	b, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	if path == "" {
		_, err = stdout.Write(b)
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// summaryText is the short summary of the report, a line for all queries,
// one for each group, the missing queries, and the verdict.
func summaryText(rep report) string {
	var w strings.Builder
	line := func(name string, s summary) {
		fmt.Fprintf(&w, "gate: %s%d queries, nDCG@%d %.4f to %.4f, change %+.4f [%+.4f, %+.4f]; %d better, %d equal, %d worse, %d worse by at least %g\n",
			name, s.Queries, rep.K, s.Baseline, s.Candidate, s.Change, s.Interval[0], s.Interval[1], s.Better, s.Equal, s.Worse, s.WorseByDrop, rep.Drop)
	}
	line("", rep.summary)
	for _, g := range rep.Groups {
		line("group "+g.Name+": ", g.summary)
	}
	if n := len(rep.MissingBaseline); n > 0 {
		fmt.Fprintf(&w, "gate: %d queries missing from the baseline run, scored 0\n", n)
	}
	if n := len(rep.MissingCandidate); n > 0 {
		fmt.Fprintf(&w, "gate: %d queries missing from the candidate run, scored 0\n", n)
	}
	for _, f := range rep.Failures {
		fmt.Fprintln(&w, "gate: fail:", f)
	}
	if rep.Pass {
		fmt.Fprintln(&w, "gate: pass")
	}
	return w.String()
}
