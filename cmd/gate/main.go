// Command gate compares a candidate run with a baseline run on the same
// qrels, query by query, and fails the candidate when it is significantly
// worse on the mean, when its large losses significantly outnumber its large
// gains, on all queries or in a group of them, or when it loses a query that
// must hold (D066, D082, D085). It passes one that does not fail only when the
// queries show that the mean loses at most the accepted loss, and otherwise
// says that they cannot tell (D095). It says so too of a loss that documents
// without a judgement may explain, and the report lists those to judge (D100).
//
// Both runs are scored with nDCG@k as trec_eval -c scores them: a query of
// the qrels missing from a run scores 0 and is listed, and queries missing
// from the qrels are ignored, and named in the summary unless they outnumber
// the qrels' own. Two scores are equal when they print the same
// to four decimals, as trec_eval prints them. The JSON report goes to -out
// or stdout, and a short summary to stderr. Both name the queries that lose
// the most, up to -worst in the report and the first five of them in the
// summary. Both give, for the first baseline and the candidate, the share of
// the documents in a query's top k that the qrels do not judge, which count
// as not relevant, as a new engine's finds may be: ir-measures'
// 1 − Judged@k with tied scores ranked as trec_eval ranks them, by document
// ID descending, where ir-measures ranks them ascending, a query the run
// lacks counting as wholly unjudged. Beside the verdict, which they do not
// enter, they give the change in nDCG@k and its interval on judged documents
// only, as trec_eval -J scores them. The last line of the summary gives the
// lower end of the interval beside the accepted loss.
//
// The candidate fails when a query of -must had a relevant document in the
// baseline's top k and has none in the candidate's, when the queries worse
// by at least -drop significantly outnumber those better by at least -drop,
// one-sided exact sign test with p at most 0.025 (D082), when its run lacks
// a query that scored at least -drop in the baseline, or when the paired t 95%
// interval of the change in the mean lies wholly below 0 or, with -max-loss,
// wholly below minus that loss (D079, D095). With -max-drops, more than that many queries worse by
// at least -drop, those its run lacks among them, fail it in place of the
// sign test and of a missing query; -max-drops 0 is the default rule of
// gate-v0.1.0.
//
// A candidate that does not fail passes when the lower end of that interval is
// not below minus the accepted loss, at four decimals. The accepted loss is 5%
// of the baseline's mean, or -max-loss. Fewer than 6 queries never pass. For a
// candidate that neither fails nor passes the summary says about how many more
// queries would settle it (D095).
//
// A candidate that fails by the sign test, -max-drops or an interval is judged once
// more with each document that the qrels do not judge at the average gain of the
// judged ones at its place in the baseline's top k, where the qrels judge at least
// four fifths of that top k. It fails only if it fails then too (D100). Where the
// queries cannot tell and the qrels judge as much, the documents of the two top k
// that are not judged come before more queries (D116). A pass where the qrels judge
// as much of the candidate's top k and less of a baseline's is "cannot tell" as well,
// with the documents of that baseline to judge (D136), and so it is by the top 10
// where k is more (D139).
//
// With -metric recall@20 the measure is Recall@20, trec_eval's recall.20, and a
// query is worse or better by a large amount when it lost every relevant document
// from its top 20 or found a first one. The interval is that of two more queries,
// one that lost all it had and one that gained as much (D105). A candidate whose top
// 20 of every query holds the baseline's documents passes, in any order, and a run
// that seems to have been cut above 20 is an error (D107). A line says when the document
// IDs may have changed between the two runs, as they do with new chunks (D108).
//
// Each of the G groups of -groups is judged by the sign test and the interval
// as the whole is, at 0.025/G, and one that fails fails the candidate (D085).
// A group that does not fail leaves the verdict to the whole. The summary names
// a group that would pass even if every query in it scored 0.
//
// -baseline may be given more than once: the first is the run serving now,
// with which the candidate is compared, and the others are runs of rebuilds
// of its index. The most queries worse by at least -drop from one of these
// runs to another, over every ordered pair, is the rebuild floor, and the
// candidate may have as many whatever the sign test gives, or with
// -max-drops as many as the larger of the floor and -max-drops; the most
// negative change in the mean from one of these runs to another is a loss that
// is accepted, proven or not, where it is larger than the other (D071). A
// rebuild's run that lacks a query of the qrels with a relevant document
// that the first holds is an error, as is the first when it lacks one the
// candidate holds (D074). The line "q7 Q0 none 1 0 none" says that a run found
// nothing for q7 (D087): the run holds the query, which scores 0 and is listed with
// those that it lacks. In the candidate's run no rule but -must fails on it alone,
// and the last line names it (D112).
//
// Qrels that judge no document relevant are an error. A run that writes a
// query ID of the qrels, or those of some judged documents, without their
// leading zeros or with a ".0" is an error, and so are two runs that lack most
// queries of the qrels and hold others (D086). A run that shares no query ID with the qrels is an error, as is a
// run whose top k holds no document the qrels judge for any query, because
// its document IDs are not the qrels' or because it found none, and a run
// whose score rises with the rank in most of its queries, as a distance does,
// or whose lines all have the same score in most of its queries while their
// ranks differ, or whose ranks say another order than its scores in any of them,
// since nDCG orders a run by score. The answer to an _msearch whose scores do not
// fall down its hits, as with sort, has the order of the hits (D135). Two runs whose
// means are both 0 are "cannot tell" (D137). BEIR's qrels, a header line
// and three columns, read as TREC qrels with iteration 0. A run may be JSON,
// {"q1": {"d1": 0.9}}, or the answer to an _msearch saved with its queries in the
// order sent, {"queries": {"q1": "text"}, "responses": [...]}, and qrels may be
// {"q1": {"d1": 1}} (D099, D115). Two files that give a query two texts are an
// error, since one of the runs is from before the text changed. So are runs of
// which one was cut at fewer documents a query than another holds, where as many of
// each change the verdict (D119). A file compressed
// with gzip reads as the file it holds, and one compressed with bzip2, xz or
// zstd, a file in UTF-16, a run or qrels file in CSV and two files
// joined that each start with a UTF-8 byte order mark are errors.
//
// Exit status: 0 when the candidate passes, 1 on an error such as a wrong or
// unreadable input, 2 when the candidate fails, 3 when the queries cannot tell.
package main

import (
	"bufio"
	"bytes"
	"cmp"
	"compress/gzip"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func main() {
	os.Exit(gate(os.Args[1:], os.Stdout, os.Stderr))
}

// options are the measure's depth and the fail rules. countRule is whether
// -max-drops was given: maxDrops then bounds the queries worse by at least
// drop, which the sign test judges without it. metric is the value of -metric,
// or "" for nDCG; with it drop is lostAll. texts are those of the queries that a
// file gives, by ID.
type options struct {
	k, worst, maxDrops int
	drop               float64
	maxLoss            loss
	countRule          bool
	metric             string
	texts              map[string]string
	judge              string // the path of the page to judge with, or ""
}

// lostAll is the drop with Recall: a query counts when its top k held relevant
// documents and holds none now. With one relevant document a query that is
// every loss, and with many a loss of 0.5 hides that all are gone (D105).
const lostAll = 0

// setMetric takes the value of -metric.
func (o *options) setMetric(v string) error {
	depth, ok := strings.CutPrefix(v, "recall@")
	k, err := strconv.Atoi(depth)
	if !ok || err != nil || k < 1 {
		return errors.New("want recall@ and a depth, such as recall@20; without -metric the gate judges nDCG at -k")
	}
	o.metric, o.k, o.drop = v, k, lostAll
	return nil
}

// measure is the name of the measure for the summary.
func (o options) measure() string {
	if o.metric != "" {
		return fmt.Sprintf("Recall@%d", o.k)
	}
	return fmt.Sprintf("nDCG@%d", o.k)
}

// query is the name of a query in a line: its ID, and the first 60 characters of
// its text where a file gives it, on one line, since a line of a job's log that
// starts with :: is a command to GitHub (D125).
func (o options) query(qid string) string {
	text := []rune(strings.Join(strings.FieldsFunc(o.texts[qid], func(r rune) bool { return unicode.IsSpace(r) || unicode.IsControl(r) }), " "))
	switch {
	case len(text) == 0:
		return qid
	case len(text) > 60:
		text = append(text[:60], '…')
	}
	return fmt.Sprintf("%s %q", qid, string(text))
}

// queries names the first five queries of qids, and says how many more there are.
func (o options) queries(qids []string) string {
	var names []string
	for _, qid := range qids {
		names = append(names, o.query(qid))
	}
	return listed(names, 5)
}

// phrases are the words of the summary for the large changes: what a query with
// a large loss did, and one with a large gain, as in "8 worse by at least 0.5"; the
// queries of the sign test and those that they are held against; the start of a
// failure, what the others did in it, and its end.
type phrases struct{ lost, gained, losers, winners, failure, others, scale string }

func (o options) phrases() phrases {
	if o.metric != "" {
		const lost, gained = "lost every relevant document", "found a first one"
		return phrases{lost, gained, "that " + lost, "that " + gained, fmt.Sprintf("%s from the top %d", lost, o.k), "that " + gained, ""}
	}
	by := fmt.Sprintf(" by at least %g", o.drop)
	return phrases{"worse" + by, "better" + by, "worse" + by, "better by as much", "got much worse", "that got much better", fmt.Sprintf(" at least %g on %s's scale from 0 to 1", o.drop, o.measure())}
}

// score is a query's measure on ranked, by the gains of its documents.
func (o options) score(gains map[string]int, ranked []eval.Hit) float64 {
	if o.metric == "" {
		return eval.NDCG(gains, ranked, o.k)
	}
	found, all := 0, 0
	for _, g := range gains {
		all += max(g, 0)
	}
	for _, h := range ranked[:min(o.k, len(ranked))] {
		found += max(gains[h.DocID], 0)
	}
	return float64(found) / float64(max(all, 1))
}

// gains are what the measure adds up for the documents of the qrels: their
// grades, or for Recall 1 for each relevant one, so that score is trec_eval's
// recall.k.
func (o options) gains(qrels eval.Qrels) eval.Qrels {
	if o.metric == "" {
		return qrels
	}
	out := eval.Qrels{}
	for qid, judged := range qrels {
		out[qid] = map[string]int{}
		for doc, g := range judged {
			out[qid][doc] = min(max(g, 0), 1)
		}
	}
	return out
}

// loss is the value of -max-loss: a loss in the mean nDCG@k, or a share of the
// baseline's mean, and its text. given is whether the flag was given: a loss
// that is accepted by default still fails when the queries prove it (D095).
type loss struct {
	text         string
	value        float64
	share, given bool
}

func (l *loss) String() string { return l.text }

func (l *loss) Set(v string) error {
	number, share := strings.CutSuffix(v, "%")
	n, err := strconv.ParseFloat(number, 64)
	if share {
		n /= 100
	}
	if err != nil || !(n >= 0 && n <= 1) {
		return errors.New("want a loss in the mean nDCG@k from 0 to 1, such as 0.02, or a share of the baseline's mean, such as 3%")
	}
	*l = loss{v, n, share, true}
	return nil
}

// of returns the loss from the baseline's mean base.
func (l loss) of(base float64) float64 {
	if l.share {
		return l.value * base
	}
	return l.value
}

// version is that of CHANGELOG.md's newest section with one, whose tag the
// release makes.
const version = "gate-v0.8.0"

// level is the one-sided p-value at which the sign test and the interval of
// the change, a 95% one, fail a candidate; the groups share it (D085).
const level = 0.025

// mostUnjudged is the unjudged share of the baseline's top k up to which its
// judged documents say what an unjudged one is worth. Qrels that list relevant
// documents alone have a higher share in most searches, and would make every
// document that they do not list a relevant one (D100).
const mostUnjudged = 0.2

// judgedTo are the depths at which a pass is held against the judgements of both sides:
// k, and 10 where k is more, to which teams judge most often. By the top 20 alone a
// search of which 10 documents were judged looks as if it had not been judged (D139).
func judgedTo(k int) []int {
	return append([]int{k}, slices.DeleteFunc([]int{10}, func(depth int) bool { return depth >= k })...)
}

func defaults() options {
	return options{k: 10, worst: 20, maxDrops: -1, drop: 0.5, maxLoss: loss{text: "5%", value: 0.05, share: true}}
}

// pair is one query's nDCG@k in the two runs.
type pair struct {
	QID                 string
	Baseline, Candidate float64
}

// summary holds the means of a set of queries, the change and its paired t
// interval within [-1, 1], 95% for the whole, how many queries are better,
// equal and worse, how many are worse and better by at least -drop, and the
// sign test's p-value of these two.
type summary struct {
	Queries      int        `json:"queries"`
	Baseline     float64    `json:"baseline"`
	Candidate    float64    `json:"candidate"`
	Change       float64    `json:"change"`
	Interval     [2]float64 `json:"interval"`
	Better       int        `json:"better"`
	Equal        int        `json:"equal"`
	Worse        int        `json:"worse"`
	WorseByDrop  int        `json:"worse_by_drop"`
	BetterByDrop int        `json:"better_by_drop"`
	SignTestP    float64    `json:"sign_test_p"`
	half         float64    // half the width of the t interval before it is cut to [-1, 1]
}

// group is a group's summary, with the interval of its level, and its verdict
// (D085). FailsIfAllZero is whether it would fail if every query in it scored
// 0, which a group of few queries may not, though it fails on a smaller loss
// that is more even.
type group struct {
	Name string `json:"name"`
	summary
	RebuildFloor   *floor `json:"rebuild_floor,omitempty"`
	FailsIfAllZero bool   `json:"fails_if_all_zero"`
	Pass           bool   `json:"pass"`
}

// regression is a query that is worse in the candidate, with its text if
// -queries gives it and the relevant documents that it lost or that fell.
type regression struct {
	QID       string  `json:"qid"`
	Query     string  `json:"query,omitempty"`
	Baseline  float64 `json:"baseline"`
	Candidate float64 `json:"candidate"`
	Change    float64 `json:"change"`
	Fell      []moved `json:"fell"`
}

// moved is a relevant document of the baseline's top k and its place in the
// two runs, 0 where the candidate's does not hold it.
type moved struct {
	Document string `json:"document"`
	Grade    int    `json:"grade"`
	From     int    `json:"from"`
	To       int    `json:"to"`
}

// floor is the most queries worse by at least -drop from one baseline run
// to another and the most negative change in the mean, each with the first
// ordered pair of runs that has it.
type floor struct {
	WorseByDrop int     `json:"worse_by_drop"`
	From        string  `json:"from"`
	To          string  `json:"to"`
	Change      float64 `json:"change"`
	ChangeFrom  string  `json:"change_from"`
	ChangeTo    string  `json:"change_to"`
}

// unjudged is, for the first baseline and the candidate, the mean over the
// queries of the qrels of unjudgedShare, 1 for a query the run lacks:
// 1 − Judged@k of ir-measures, with tied scores ranked as trec_eval ranks
// them, by document ID descending, where ir-measures ranks them ascending.
type unjudged struct {
	Baseline  float64 `json:"baseline"`
	Candidate float64 `json:"candidate"`
}

// judgedOnly is the mean nDCG@k of the first baseline and of the candidate,
// the change and its interval, with the documents the qrels do not judge,
// or judge below 0, left out of each run before it is ranked, as trec_eval
// -J leaves them out.
type judgedOnly struct {
	Baseline  float64    `json:"baseline"`
	Candidate float64    `json:"candidate"`
	Change    float64    `json:"change"`
	Interval  [2]float64 `json:"interval"`
}

// report is the JSON report. MaxDrops is -1 without -max-drops, which no
// -max-drops can be, so that a reader that knows the count rule alone does
// not take it for 0 allowed, as it could a null. DropRule is the rule that
// judged the queries worse by at least -drop, "sign-test" or "max-drops".
// MaxLoss is the accepted loss, that of the rebuild floor included. Verdict is
// "pass", "fail" or "cannot tell", and MoreQueries, with "cannot tell" alone,
// about how many more queries would settle it, or 0 where more would probably
// not pass the candidate or documents are to be judged first. ToJudge has these,
// with "cannot tell" alone: where they may explain a loss it stands in place of
// "fail".
type report struct {
	Metric       string  `json:"metric,omitempty"`
	K            int     `json:"k"`
	Drop         float64 `json:"drop"`
	MaxDrops     int     `json:"max_drops"`
	DropRule     string  `json:"drop_rule"`
	MaxLoss      float64 `json:"max_loss"`
	RebuildFloor *floor  `json:"rebuild_floor,omitempty"`
	summary
	Unjudged         unjudged     `json:"unjudged"`
	JudgedOnly       judgedOnly   `json:"judged_only"`
	Groups           []group      `json:"groups"`
	Worst            []regression `json:"worst"`
	MissingBaseline  []string     `json:"missing_from_baseline"`
	MissingCandidate []string     `json:"missing_from_candidate"`
	MustLost         []string     `json:"must_lost"`
	ToJudge          []unseen     `json:"to_judge"`
	Failures         []string     `json:"failures"`
	Verdict          string       `json:"verdict"`
	MoreQueries      int          `json:"more_queries"`
	Pass             bool         `json:"pass"`
	accepted         string       // what the accepted loss is, for the summary alone
	note             string       // on runs that were saved to different depths, or on flags that count for nothing without qrels, for the summary alone
	known, lost      int          // where ToJudge may explain a loss, the relevant documents in the baseline's top k and those of them that the candidate's lacks, for the summary alone
	unknown          []string     // the queries of the first baseline and the candidate that the qrels lack, for the summary alone
	hints            []string     // what may be wrong with the files or the flags though the verdict stands, for the summary alone
	ids              string       // a query and a document of the qrels and of the baseline, for the summary alone
	unrun            [2][]string  // the queries missing from the baseline and from the candidate that these do not even hold without a document, for the summary alone
	oneSided         string       // where a pass may come from a baseline's unjudged documents, which run and their share, for the summary alone
	empty            string       // the queries that the candidate answers with nothing and the baseline did not, for the end of the verdict's line
	same             bool         // whether every query has the same documents in both top k, whatever their order, for the summary alone
	opt              options      // for the summary alone
	sheet            sheet        // the page of -judge
	texts            string       // on documents with two texts, for the summary alone
	recall           recallNotes  // with -metric, for the summary alone
}

// recallNotes are what a reader of Recall@k has to know beside it: the highest
// mean that the qrels allow, and how many queries hold it below 1, since they have
// no relevant document or more than k of them; how many queries each run answers
// with fewer than k documents (D107).
type recallNotes struct {
	most          float64
	without, over int
	short         [2]int
}

// paths is a flag that may be given more than once.
type paths []string

func (p *paths) String() string { return strings.Join(*p, " ") }

func (p *paths) Set(v string) error {
	*p = append(*p, v)
	return nil
}

// gate runs the command and returns its exit status.
func gate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("gate", flag.ContinueOnError)
	fs.SetOutput(io.Discard) // the flag package would print the usage after an error, whose line a workflow shows
	fs.Usage = func() {}
	usage := func() {
		fmt.Fprint(stderr, "Usage: gate -qrels file -baseline run [-baseline run]... -candidate run [flags]\n\n"+ //nolint:errcheck // help text; the exit status does not depend on it
			"Exit status: 0 when the candidate passes, 1 on an error such as a wrong or unreadable input, 2 when the candidate fails, 3 when the queries cannot tell.\n\n"+
			"A pass takes queries that show that the average loses at most 5% of the baseline's, or -max-loss. Judge 100 queries or more: with 25, some candidates that lose more pass in 1 of 10 tries.\n\nFlags:\n")
		fs.SetOutput(stderr)
		fs.PrintDefaults()
	}
	opt := defaults()
	qrelsPath := fs.String("qrels", "", "qrels, a TREC file or JSON, {\"q1\": {\"d1\": 1}}")
	var basePaths paths
	fs.Var(&basePaths, "baseline", "run of the baseline, the search serving now, a TREC file or JSON, {\"q1\": {\"d1\": 0.9}}; given again, a run of a rebuild of its index, for the rebuild floor")
	candPath := fs.String("candidate", "", "run of the candidate, as -baseline")
	groupsPath := fs.String("groups", "", "file of query ID, tab, group name per line; each group is judged as the whole is")
	mustPath := fs.String("must", "", "file of query IDs whose top k must keep a relevant document")
	fs.StringVar(&opt.judge, "judge", "", "file for a page, to open in a browser, that shows each document to judge beside its question and saves the grades as the qrels; without -qrels it holds the first -k documents of both runs")
	queriesPath := fs.String("queries", "", "JSON file of the queries' texts by ID, {\"q1\": \"text\"}, for the summary and the report; a run that is the answer to an _msearch holds them itself")
	out := fs.String("out", "", "file for the JSON report (default stdout)")
	fs.Func("metric", "what to judge in place of nDCG at -k: `recall@20`, the share of a query's relevant documents in the top 20, or another depth. A large loss is then that of every relevant document", opt.setMetric)
	fs.IntVar(&opt.k, "k", opt.k, "depth of nDCG")
	fs.IntVar(&opt.worst, "worst", opt.worst, "number of the worst regressions to list in the report; the summary lists the first five of them")
	fs.Float64Var(&opt.drop, "drop", opt.drop, "a drop in nDCG@k that counts as large")
	// As fs.IntVar reads a number, whose default -help would print as -1.
	fs.Func("max-drops", "fail on more than `N` queries worse by at least -drop; without it, fail when they significantly outnumber the queries better by at least -drop (one-sided exact sign test, p at most 0.025) or when the candidate's run lacks one that scored at least -drop in the baseline", func(v string) error {
		n, err := strconv.ParseInt(v, 0, strconv.IntSize)
		opt.maxDrops, opt.countRule = int(n), true
		return err
	})
	fs.Var(&opt.maxLoss, "max-loss", "the `loss` in the mean nDCG@k that is accepted, such as 0.02, or as a share of the baseline's mean, such as 3%; the candidate passes when the paired t 95% interval of the change shows no more. Without the flag a loss that the interval proves fails, however small")
	var minChange *string
	fs.Func("min-change", "gone; -max-loss takes its place", func(v string) error {
		minChange = &v
		return nil
	})
	showVersion := fs.Bool("version", false, "print the gate's version and the commit it was built from, and exit")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			usage()
			return 0
		}
		fmt.Fprintln(stderr, "gate:", err) //nolint:errcheck // the exit status reports the error
		return 1
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	if set["metric"] && (set["k"] || set["drop"]) {
		fmt.Fprintln(stderr, "gate: -k and -drop are for nDCG: -metric has its own depth, as in recall@20, and its large loss is that of every relevant document") //nolint:errcheck // the exit status reports the error
		return 1
	}
	// The flag package stops at the first argument of no flag, as a shell
	// glob after -baseline gives, and would leave the rest unread.
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "gate: unexpected argument %s; give each run its own flag, as in -baseline serving.run -baseline rebuild-1.run\n", fs.Arg(0)) //nolint:errcheck // the exit status reports the error
		return 1
	}
	// Of a flag given twice the flag package keeps the last value, without a word.
	given := map[string]bool{}
	for i := 0; i < len(args); i++ {
		name, _, hasValue := strings.Cut(strings.TrimLeft(args[i], "-"), "=")
		if given[name] && name != "baseline" {
			more := map[string]string{"metric": "; judge.py of docs/OWN-DATA.md gives it itself", "out": "; the GitHub action gives it itself", "judge": "; the GitHub action gives it itself"}[name]
			fmt.Fprintf(stderr, "gate: -%s is given twice, and the last one alone would count; give it once%s\n", name, more) //nolint:errcheck // the exit status reports the error
			return 1
		}
		given[name] = true
		if !hasValue && name != "version" { // the one flag that takes no value
			i++
		}
	}
	if minChange != nil {
		fmt.Fprintln(stderr, "gate: -min-change is gone:", inPlaceOf(*minChange)) //nolint:errcheck // the exit status reports the error
		return 1
	}
	if *showVersion {
		module := ""
		if info, ok := debug.ReadBuildInfo(); ok {
			module = info.Main.Version
		}
		if _, err := fmt.Fprintln(stdout, version+", commit "+commit(module)); err != nil {
			return 1
		}
		return 0
	}
	rep, err := check(*qrelsPath, basePaths, *candPath, *groupsPath, *mustPath, *queriesPath, opt)
	if err == nil {
		err = write(*out, stdout, rep)
	}
	if err == nil && opt.judge != "" {
		err = rep.sheet.write(opt.judge)
	}
	if err == nil {
		_, err = io.WriteString(stderr, summaryText(rep))
	}
	if err != nil {
		fmt.Fprintln(stderr, "gate:", err) //nolint:errcheck // the exit status reports the error
		return 1
	}
	return map[string]int{pass: 0, fail: 2, cannotTell: 3}[rep.Verdict]
}

// The verdicts of a report.
const pass, fail, cannotTell = "pass", "fail", "cannot tell"

// inPlaceOf says what to write in place of -min-change v, the lowest upper end
// that gate-v0.4.0 allowed for the interval of the change.
func inPlaceOf(v string) string {
	n, err := strconv.ParseFloat(v, 64)
	switch {
	case err != nil:
		return "-max-loss 0.02 accepts a loss of 0.02 in the mean"
	case n < 0:
		return fmt.Sprintf("write -max-loss %[1]g in place of -min-change %[2]s; it fails the same candidates, and passes one only when the queries show that it loses no more; %[1]g can be a large loss where scores are low, so if in doubt write -max-loss 5%%", min(-n, 1), v)
	case n == 0:
		return "0 was its default, so leave it out; a loss that the queries prove still fails, and a pass now takes queries that show a loss of at most 5%, or what -max-loss gives"
	}
	return fmt.Sprintf("to ask for proof that the candidate is no worse, write -max-loss 0, which passes it only when the interval of the change does not reach below 0; -min-change %s failed only a candidate proven to gain less than %s, and let through one that the queries said little about", v, v)
}

// commit is the commit in module, the version that the go command writes into
// a binary built from a checkout or by go install, which ends with 12 digits of
// it: v0.0.0-20261222150022-c89354eda056, with +dirty after it when the
// checkout was modified. A binary built without it says unknown.
func commit(module string) string {
	i := strings.LastIndex(module, "-")
	if i < 0 {
		return "unknown"
	}
	return module[i+1:]
}

// check reads the inputs, scores the runs and compares the candidate with
// the first baseline.
func check(qrelsPath string, basePaths []string, candPath, groupsPath, mustPath, queriesPath string, opt options) (report, error) {
	switch {
	case qrelsPath == "" && opt.judge == "" || len(basePaths) == 0 || candPath == "":
		return report{}, errors.New("-qrels, -baseline and -candidate are required; where nobody has judged anything yet, -judge judge.html in place of -qrels writes a page to do it with")
	case opt.k < 1:
		return report{}, fmt.Errorf("-k %d is below 1", opt.k)
	case opt.worst < 0:
		return report{}, fmt.Errorf("-worst %d is below 0", opt.worst)
	case opt.countRule && opt.maxDrops < 0:
		return report{}, fmt.Errorf("-max-drops %d is below 0", opt.maxDrops)
	case opt.metric == "" && !(opt.drop > 0 && opt.drop <= 1):
		return report{}, fmt.Errorf("-drop %g is not in (0, 1]", opt.drop)
	}
	if info, err := os.Stat(opt.judge); err == nil && info.Mode().IsRegular() { // a pipe would wait for a writer
		if old, err := os.ReadFile(opt.judge); err == nil && len(old) > 0 && !bytes.HasPrefix(old, []byte("<!DOCTYPE html>")) {
			return report{}, fmt.Errorf("-judge %s would write the page over a file that is no page; the judgements go to -qrels, and -judge takes a new name, such as judge.html", opt.judge)
		}
	}
	if qrelsPath == "" {
		rep, err := firstRound(basePaths[0], candPath, queriesPath, opt)
		if groupsPath != "" || mustPath != "" || len(basePaths) > 1 {
			rep.note = "-groups, -must and every -baseline after the first count only once there are judgements, with -qrels"
		}
		return rep, err
	}
	qrels, err := read(qrelsPath, eval.ReadQrels)
	if err != nil {
		return report{}, err
	}
	if len(qrels) == 0 {
		return report{}, fmt.Errorf("%s holds no query", qrelsPath)
	}
	qids, gains := slices.Sorted(maps.Keys(qrels)), opt.gains(qrels)
	lowest, highest := math.MaxInt, math.MinInt
	for _, judged := range qrels {
		for _, g := range judged {
			lowest, highest = min(lowest, g), max(highest, g)
		}
	}
	if !slices.ContainsFunc(qids, func(qid string) bool { return relevant(qrels[qid]) }) {
		return report{}, fmt.Errorf("%s judges no document relevant: no grade is above 0, so every run would score 0 on every query", qrelsPath)
	}
	src := newSources(opt.k)
	opt.texts = src.texts
	counts := func(qid string) bool { return qrels[qid] != nil }
	if queriesPath != "" {
		queries, err := read(queriesPath, eval.ReadQueries)
		if err == nil {
			err = src.learn(queriesPath, queries, counts)
		}
		if err != nil {
			return report{}, err
		}
	}
	unknown := map[string][]string{}
	var hints []string
	// cut keeps of the run read from path what the rules and the report need, so
	// that a large run is not held while the next is read, and notes in unknown
	// the run's queries that the qrels lack. A run whose top k holds a document
	// the qrels judge for no query is an error.
	noneIsDoc := slices.ContainsFunc(qids, func(qid string) bool { _, ok := qrels[qid]["none"]; return ok })
	cut := func(path string) (scored, error) {
		run, queries, others, err := readRun(path, qrels, opt, src.passage)
		if err == nil {
			err = src.learn(path, queries, counts)
		}
		if err != nil {
			return scored{}, err
		}
		unknown[path] = others
		if queries.ByHits > 0 {
			hints = append(hints, byHits(path, queries))
		}
		s, depths := scored{own: eval.Run{}, places: map[string]map[string]int{}, only: make([]float64, len(qids)), others: eval.Run{}, ids: example(run)}, []int{}
		for _, qid := range others {
			if _, ok := src.texts[qid]; ok && opt.judge != "" {
				s.others[qid] = topOf(run[qid], opt.k)
			}
		}
		for i, qid := range qids {
			hits, held := run[qid]
			if len(hits) == 1 && hits[0].DocID == "none" && !noneIsDoc { // the line that says the engine found nothing (D087)
				hits = nil
			}
			if len(hits) == 0 {
				if held {
					s.own[qid] = nil
				}
				continue
			}
			depths = append(depths, len(hits))
			ranked := eval.Ranked(hits)
			slices.SortStableFunc(hits, func(a, b eval.Hit) int { return cmp.Compare(b.Score, a.Score) })
			n := len(hits)
			for hits[n-1].Score < ranked[min(opt.k, n)-1].Score {
				n--
			}
			s.own[qid] = slices.Clone(hits[:n])
			s.places[qid] = map[string]int{}
			for j, h := range ranked {
				if qrels[qid][h.DocID] > 0 {
					s.places[qid][h.DocID] = j + 1
				}
			}
			if len(ranked) < opt.k {
				s.short++
			}
			s.only[i] = opt.score(gains[qid], slices.DeleteFunc(ranked, func(h eval.Hit) bool {
				g, ok := qrels[qid][h.DocID]
				return !ok || g < 0
			}))
		}
		if s = s.first(math.MaxInt, qids, qrels, gains, opt); s.unjudged == 1 {
			such := ""
			if found := example(s.top); found.doc != "" {
				such = fmt.Sprintf("; for query %s it has %s where the qrels have %s", opt.query(found.qid), found.doc, slices.Min(slices.Collect(maps.Keys(qrels[found.qid]))))
			}
			return scored{}, fmt.Errorf("%s: no query's top %d holds a document the qrels judge: either its document IDs are not the qrels', or it found no judged document for any query%s", path, opt.k, such)
		}
		slices.Sort(depths)
		s.cut, s.most = cutAt(depths, opt.k), depths[len(depths)-1]
		if n, of := shortAt(depths, s.cut, opt.k); opt.metric != "" && n > 0 {
			return scored{}, fmt.Errorf("%s holds at most %d documents for %d of its %d queries, as a run does that was cut there, so Recall@%d cannot be told from it; write %[5]d for each query into every run; if this search uses no more than %[2]d on purpose, as a prompt with longer passages does, fill each query up to %[5]d with made-up documents below its own, such as empty-%[6]d; -metric recall@%[2]d is right only where both searches use no more than %[2]d, and else hides what the other one finds below place %[2]d", path, n, of, len(depths), opt.k, n+1)
		}
		return s, nil
	}
	var runs []scored // the baselines, and the candidate last
	for i, path := range append(slices.Clone(basePaths), candPath) {
		run, err := cut(path)
		if err != nil {
			return report{}, err
		}
		runs = append(runs, run)
		if lacks := lacking(qrels, run.top, runs[0].top); i < len(basePaths) && len(lacks) > 0 {
			return report{}, opt.lacksQueries(path, basePaths[0], "the rebuild", lacks)
		}
	}
	base, cand := runs[0], runs[len(runs)-1]
	// A query the first baseline lacks would score 0 there, as in a run cut
	// short, and hide what the candidate loses on the others (D074).
	if lacks := lacking(qrels, base.top, cand.top); len(lacks) > 0 {
		return report{}, opt.lacksQueries(basePaths[0], candPath, "production", lacks)
	}
	// Queries that neither run holds score 0 in both. Where the runs hold
	// others instead, their IDs are not the qrels' (D086).
	var neither []string
	judged := 0
	for _, qid := range qids {
		if relevant(qrels[qid]) {
			judged++
			_, inBase := base.top[qid]
			_, inCand := cand.top[qid]
			if !inBase && !inCand {
				neither = append(neither, qid)
			}
		}
	}
	if others := unknown[basePaths[0]]; 2*len(neither) > judged && len(others) > 0 && len(unknown[candPath]) > 0 {
		return report{}, fmt.Errorf("%s and %s lack %d of the %d queries with a relevant document and hold others, such as %s where the qrels have %s; write the qrels' query IDs into the runs, or take the queries that were not run out of the qrels",
			basePaths[0], candPath, len(neither), judged, others[0], neither[0])
	}
	var groups map[string][]string
	if groupsPath != "" {
		if groups, err = read(groupsPath, func(r io.Reader) (map[string][]string, error) { return readGroups(r, qrels) }); err != nil {
			return report{}, err
		}
	}
	var must []string
	if mustPath != "" {
		if must, err = read(mustPath, func(r io.Reader) ([]string, error) { return readMust(r, qrels) }); err != nil {
			return report{}, err
		}
	}
	// A query for which the search found nothing scores 0 like any other without a
	// relevant document, and only one that the run does not hold fails it (D112).
	lacks, unrun := unanswered(qrels, cand.top), missing(qrels, cand.top)
	judge := func(runs []scored) report {
		base, cand := runs[0], runs[len(basePaths)]
		mustLost := lost(qrels, base.top, cand.top, must, opt.k)
		var pairs []pair
		for i, qid := range qids {
			pairs = append(pairs, pair{qid, base.all[i], cand.all[i]})
		}
		var rebuilds *baselines
		if len(basePaths) > 1 {
			rebuilds = &baselines{paths: basePaths}
			for _, run := range runs[:len(basePaths)] {
				rebuilds.scores = append(rebuilds.scores, run.all)
			}
		}
		rep := compare(pairs, groups, mustLost, unrun, rebuilds, opt)
		rep.same = !slices.ContainsFunc(qids, func(qid string) bool { return !sameDocuments(base.top[qid], cand.top[qid]) })
		// With Recall the same documents are a fact, which takes no more queries than
		// nDCG's interval of no change does (D105), and no judgement changes it. Two
		// means of 0 compare nothing (D137).
		fact := opt.metric != "" && rep.same && rep.Baseline > 0 && !tooFew(rep.Queries, level)
		if fact && rep.Verdict == cannotTell {
			rep.Verdict, rep.Pass, rep.MoreQueries = pass, true, 0
		}
		list := []unseen{}
		if rep.Verdict != pass && printed(base.unjudged) <= printed(mostUnjudged) {
			list = src.say(toJudge(qids, qrels, base.top, cand.top, []eval.Run{base.top, cand.top}, src.texts, opt.k))
		}
		if rep.Verdict == pass && lowest <= 0 && !fact {
			var from []eval.Run
			for i, run := range runs[:len(basePaths)] {
				for j, depth := range judgedTo(opt.k) {
					if share, other := run.shares[j], cand.shares[j]; oneSided(share, other) {
						from = append(from, run.top)
						rep.oneSided = cmp.Or(rep.oneSided, fmt.Sprintf("%.4f of the top %d in %s, and %.4f in the candidate's", share, depth, basePaths[i], other))
						break
					}
				}
			}
			if rep.ToJudge = src.say(toJudge(qids, qrels, base.top, cand.top, from, src.texts, opt.k)); len(rep.ToJudge) > 0 {
				rep.Verdict, rep.Pass = cannotTell, false
			}
		}
		if rep.Verdict == cannotTell && len(list) > 0 && !tooFew(rep.Queries, level) {
			rep.ToJudge, rep.MoreQueries = list, 0
		}
		if rep.Verdict == fail && len(list) > 0 {
			supposed := supposing(gains, base.top, list, opt.k)
			for i, qid := range qids {
				// A query without results keeps its scores: no judgement gives it any.
				if _, found := slices.BinarySearch(lacks, qid); found {
					continue
				}
				pairs[i].Baseline, pairs[i].Candidate = opt.score(supposed[qid], base.top[qid]), opt.score(supposed[qid], cand.top[qid])
			}
			if other := compare(pairs, groups, mustLost, unrun, rebuilds, opt); other.Verdict != fail {
				rep.Verdict, rep.Failures, rep.ToJudge = cannotTell, []string{}, list
				for qid, hits := range base.top {
					for _, h := range hits {
						if qrels[qid][h.DocID] > 0 {
							rep.known++
							if !slices.ContainsFunc(cand.top[qid], func(c eval.Hit) bool { return c.DocID == h.DocID }) {
								rep.lost++
							}
						}
					}
				}
				for i := range rep.Groups {
					rep.Groups[i].Pass = true
				}
			}
		}
		return rep
	}
	rep := judge(runs)
	if rep.note, err = depthNote(rep, runs, append(slices.Clone(basePaths), candPath), opt, func(n int) report {
		first := slices.Clone(runs)
		for i := range first {
			first[i] = first[i].first(n, qids, qrels, gains, opt)
		}
		return judge(first)
	}); err != nil {
		return report{}, err
	}
	// The page holds what the last line asks for: the first documents to judge, or all of
	// them where a part is not enough (D136), or else the queries that have a text and no
	// judgement.
	todo := rep.ToJudge
	if rep.oneSided == "" {
		todo = todo[:min(firstLook, len(todo))]
	}
	if rep.Verdict == cannotTell && len(todo) == 0 && (rep.MoreQueries > 0 || tooFew(rep.Queries, level)) {
		both := slices.DeleteFunc(slices.Sorted(maps.Keys(base.others)), func(qid string) bool { _, ok := cand.others[qid]; return !ok })
		todo = src.say(toJudge(both, nil, base.others, cand.others, []eval.Run{base.others, cand.others}, src.texts, opt.k))
	}
	rep.sheet, rep.texts = newSheet(todo, qrels), src.note()
	if opt.judge != "" && opt.metric == "" && highest > 1 && len(todo) > 0 { // to Recall every grade above 0 is the same
		rep.sheet.Note = fmt.Sprintf("this page gives the grades 0 and 1 alone, and the highest in your qrels is %d, so a good document that is judged here counts for less than one of those; in the file that the page saves, write the grade that it should have in place of 1, or use 0 and 1 for all", highest)
	}
	var judgedPairs []pair
	for i, qid := range qids {
		judgedPairs = append(judgedPairs, pair{qid, base.only[i], cand.only[i]})
	}
	rep.MissingBaseline, rep.MissingCandidate = unanswered(qrels, base.top), lacks
	if empty := slices.DeleteFunc(slices.Clone(lacks), func(qid string) bool {
		i, _ := slices.BinarySearch(qids, qid)
		_, held := cand.top[qid]
		return !held || base.all[i] == 0
	}); len(empty) > 0 {
		rep.empty = fmt.Sprintf("; the candidate found nothing for %d queries that scored above 0 in the baseline run: %s", len(empty), opt.queries(empty))
		if rep.Verdict == fail {
			rep.Failures[len(rep.Failures)-1] += rep.empty
		}
	}
	rep.unknown = slices.Compact(slices.Sorted(slices.Values(slices.Concat(unknown[basePaths[0]], unknown[candPath]))))
	rep.unrun = [2][]string{missing(qrels, base.top), unrun}
	rep.Unjudged = unjudged{base.unjudged, cand.unjudged}
	rep.ids = fmt.Sprintf("%s has query %s with document %s, and %s query %s with document %s", qrelsPath, opt.query(qids[0]), slices.Min(slices.Collect(maps.Keys(qrels[qids[0]]))), basePaths[0], opt.query(base.ids.qid), base.ids.doc)
	if lowest > 0 && slices.ContainsFunc(runs[:len(basePaths)], func(run scored) bool { return printed(run.unjudged) <= printed(mostUnjudged) }) {
		wayOut := "if your lowest grade means useless, write 0 for it"
		if highest == 1 {
			wayOut = "if some of them are useless, give these the grade 0"
		}
		hints = append(hints, fmt.Sprintf("%s has no grade of 0 or below, so every judged document counts as relevant: right if you listed useful documents alone; %s", qrelsPath, wayOut))
	}
	if l := opt.maxLoss.of(rep.Baseline); rep.Baseline > 0 && l >= rep.Baseline {
		hints = append(hints, fmt.Sprintf("-max-loss %s accepts a loss of %.4f where the baseline's mean is %.4f, so every candidate passes by its mean; one percent is written 1%%", opt.maxLoss.text, l, rep.Baseline))
	}
	rep.hints = hints
	j := summarize(judgedPairs, opt.drop, level)
	rep.JudgedOnly = judgedOnly{j.Baseline, j.Candidate, j.Change, j.Interval}
	if opt.metric != "" {
		rep.recall = recallNotes{short: [2]int{base.short, cand.short}}
		// IDs that changed are not in the qrels, so a run that they judge whole has none.
		low := cand.top
		if rep.Candidate > rep.Baseline {
			low = base.top
		}
		if slices.ContainsFunc(qids, func(qid string) bool { return len(low[qid]) > 0 && unjudgedShare(qrels[qid], low[qid]) > 0 }) {
			if ids := otherIDs(rep.summary, base.top, cand.top, opt.k); ids != "" {
				rep.hints = append(rep.hints, ids)
			}
		}
		for _, qid := range qids {
			all := 0
			for _, g := range gains[qid] {
				all += g
			}
			switch {
			case all == 0:
				rep.recall.without++
			case all > opt.k:
				rep.recall.over++
			}
			rep.recall.most += float64(min(all, opt.k)) / float64(max(all, 1)) / float64(len(qids))
		}
	}
	for i, r := range rep.Worst {
		rep.Worst[i].Query, rep.Worst[i].Fell = src.texts[r.QID], fell(qrels[r.QID], base.top[r.QID], cand.places[r.QID])
	}
	return rep, nil
}

// sameDocuments reports whether a and b, which list no document twice, hold the
// same ones.
func sameDocuments(a, b []eval.Hit) bool {
	return len(a) == len(b) && !slices.ContainsFunc(a, func(h eval.Hit) bool {
		return !slices.ContainsFunc(b, func(o eval.Hit) bool { return o.DocID == h.DocID })
	})
}

// otherIDs is a line for two runs that are hardly of the same documents, or "":
// one Recall is less than half of the other, and less than a third of the
// candidate's top k is in the baseline's. That is so after a new way to cut the
// documents into chunks, whose IDs the qrels do not have, and where one search is far
// worse, which nothing in the files tells apart (D108).
func otherIDs(s summary, base, cand eval.Run, k int) string {
	shared, of := 0, 0
	for qid, hits := range cand {
		of += len(hits)
		for _, h := range hits {
			if slices.ContainsFunc(base[qid], func(b eval.Hit) bool { return b.DocID == h.DocID }) {
				shared++
			}
		}
	}
	if 3*shared >= of || 2*min(s.Baseline, s.Candidate) >= max(s.Baseline, s.Candidate) {
		return ""
	}
	fits := "baseline"
	if s.Candidate > s.Baseline {
		fits = "candidate"
	}
	return fmt.Sprintf("one Recall is less than half of the other, and %.0f%% of the candidate's top %d are in the baseline's: either one search is far worse, or the document IDs changed, as they do with new chunks, and the qrels fit the %s's alone; https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#judge-a-list-of-questions-with-answers says how to judge answers in place of chunks", 100*float64(shared)/float64(of), k, fits)
}

// unseen is a document of the top k of the baseline or the candidate that the
// qrels do not list, whatever the grade, with its place in each, 0 where the top
// k does not hold it.
type unseen struct {
	QID       string `json:"qid"`
	Query     string `json:"query,omitempty"`
	Document  string `json:"document"`
	Text      string `json:"text,omitempty"`
	Baseline  int    `json:"baseline"`
	Candidate int    `json:"candidate"`
}

// oneSided reports whether a pass may come from a baseline's unjudged documents,
// by the unjudged shares of its top k and of the candidate's: what the candidate
// found was judged, and what the baseline found was not (D136).
func oneSided(baseline, candidate float64) bool {
	return printed(candidate) <= printed(mostUnjudged) && printed(baseline) > printed(mostUnjudged)
}

// toJudge returns the documents of the runs in from to judge, by the best of their
// places there, so that the list down to any place is a pool of these runs to that
// depth, and by query ID where that is the same (D100).
func toJudge(qids []string, qrels eval.Qrels, base, cand eval.Run, from []eval.Run, texts map[string]string, k int) []unseen {
	out, seen := []unseen{}, map[[2]string]bool{}
	for i := range k {
		for _, qid := range qids {
			place := func(run eval.Run, doc string) int {
				return 1 + slices.IndexFunc(run[qid], func(h eval.Hit) bool { return h.DocID == doc })
			}
			for _, run := range from {
				if i >= len(run[qid]) {
					continue
				}
				doc := run[qid][i].DocID
				if _, listed := qrels[qid][doc]; !listed && !seen[[2]string{qid, doc}] {
					seen[[2]string{qid, doc}] = true
					out = append(out, unseen{qid, texts[qid], doc, "", place(base, doc), place(cand, doc)})
				}
			}
		}
	}
	return out
}

// supposing returns the qrels with each document of list, which nobody has
// judged, at the average gain of the judged ones at its place in the baseline's
// top k, the better of its two places. The grades are in millionths, since nDCG
// depends on their ratios alone (D100).
func supposing(qrels eval.Qrels, base eval.Run, list []unseen, k int) eval.Qrels {
	const unit = 1e6
	out, sum, n := eval.Qrels{}, make([]float64, k), make([]float64, k)
	for qid, judged := range qrels {
		out[qid] = map[string]int{}
		for doc, g := range judged {
			out[qid][doc] = g * unit
		}
		for i, h := range base[qid] {
			if g, ok := judged[h.DocID]; ok {
				sum[i], n[i] = sum[i]+float64(max(g, 0)), n[i]+1
			}
		}
	}
	for _, u := range list {
		i := cmp.Or(min(u.Baseline, u.Candidate), max(u.Baseline, u.Candidate)) - 1
		out[u.QID][u.Document] = int(math.Round(unit * sum[i] / max(n[i], 1)))
	}
	return out
}

// scored is what is kept of a run: the top k of each query of the qrels in
// trec_eval's order, the places of its relevant documents in the whole run, its
// measure in the order of the query IDs, the same on judged documents only, its
// unjudged share and that at each depth of judgedTo, the number of documents that it is cut at, or 0, the most of a
// query, and how many queries it answers with fewer than k documents.
// own is what its top k comes from: the documents in the order of the run, by score
// and then by place, down to the last with the score of place k. others has the top k
// of the queries that the qrels lack and that have a text, for the page of -judge. ids
// is an example of the run as it was read.
type scored struct {
	own, top  eval.Run
	others    eval.Run
	places    map[string]map[string]int
	all, only []float64
	unjudged  float64
	shares    []float64
	cut, most int
	short     int
	ids       ids
}

// ids is a query and one of its documents, for a reader to hold beside another file's.
type ids struct{ qid, doc string }

// example returns the first query of run with a document, in ID order, and the first
// of its documents.
func example(run eval.Run) ids {
	for _, qid := range slices.Sorted(maps.Keys(run)) {
		if hits := run[qid]; len(hits) > 0 {
			return ids{qid, slices.MinFunc(hits, func(a, b eval.Hit) int { return strings.Compare(a.DocID, b.DocID) }).DocID}
		}
	}
	return ids{}
}

// first returns the run as it would be had it been saved with n documents a query.
func (s scored) first(n int, qids []string, qrels, gains eval.Qrels, opt options) scored {
	at := judgedTo(opt.k)
	s.top, s.all, s.shares = eval.Run{}, make([]float64, len(qids)), make([]float64, len(at))
	for i, qid := range qids {
		own, held := s.own[qid]
		if len(own) == 0 {
			if held {
				s.top[qid] = nil
			}
			for j := range at {
				s.shares[j]++
			}
			continue
		}
		top := eval.Ranked(own[:min(n, len(own))])
		s.top[qid] = slices.Clip(top[:min(opt.k, len(top))])
		s.all[i] = opt.score(gains[qid], s.top[qid])
		for j, depth := range at {
			s.shares[j] += unjudgedShare(qrels[qid], s.top[qid][:min(depth, len(s.top[qid]))])
		}
	}
	for j := range at {
		s.shares[j] /= float64(len(qids))
	}
	s.unjudged = s.shares[0]
	return s
}

// cutAt returns the number of documents a query that a run was cut at when it was
// saved, from the sorted numbers that its queries have, or 0: a fifth of the queries
// or more have exactly as many, and no more of them have more. Fewer than 10 queries
// do not show it. A search that finds
// fewer for the rest is cut there too. Of two such numbers it is the least from k up,
// or else the highest below k (D119).
func cutAt(depths []int, k int) int {
	at := 0
	for i := 0; i < len(depths) && at < k && len(depths) >= 10; {
		more := len(depths) - i
		for i < len(depths) && depths[i] == depths[len(depths)-more] {
			i++
		}
		if same := more - (len(depths) - i); 5*same >= len(depths) && len(depths)-i <= same {
			at = depths[i-1]
		}
	}
	return at
}

// shortAt returns the number of documents below k at which a run ends for nearly all
// of its queries, from their sorted numbers, and how many end there, or 0: the most of
// a query, or the number cut that cutAt gives where more than half of the queries have
// just as many and no more than a tenth have more, as where a few were run again
// deeper. Recall@k cannot be told from such a run. A limit on the score leaves lists of
// many lengths, some of them of k (D107).
func shortAt(depths []int, cut, k int) (n, of int) {
	all := len(depths)
	below, _ := slices.BinarySearch(depths, cut)
	upTo, _ := slices.BinarySearch(depths, cut+1)
	if most := depths[all-1]; most < k {
		return most, all
	}
	if cut < k && 2*(upTo-below) > all && 10*(all-upTo) <= all {
		return cut, upTo
	}
	return 0, 0
}

// depthNote looks at how many documents a query the runs hold, the baselines and
// the candidate last. Documents with equal scores take other places where a run holds
// more of them, so where one is cut at fewer than another holds, first judges them
// again with the first n of each. Another verdict is an error. Below k a cut takes
// documents out of a top k. A search may also find that few, so there the note says
// what the difference does. Only a rebuild with no more for any query is an error,
// where the search finds more, unless the serving run has mostly as many (D119).
func depthNote(rep report, runs []scored, paths []string, opt options, first func(n int) report) (string, error) {
	k := opt.k
	last := len(runs) - 1
	short, most := 0, 0
	for i, run := range runs {
		if 0 < i && i < last && 0 < run.cut && run.cut < k && run.most == run.cut && runs[0].cut != run.cut && runs[0].most > run.cut {
			return "", fmt.Errorf("%s was cut at %d documents a query, below -k %d, and %s has up to %d, though both are of one search: what it lacks would count as a loss that a rebuild makes and that the candidate may make too; save as many in both", paths[i], run.cut, k, paths[0], runs[0].most)
		}
		if run.cut >= k && (runs[short].cut < k || run.cut < runs[short].cut) {
			short = i
		}
		most = max(most, run.most)
	}
	less, more, name, other, as := runs[0], runs[last], "baseline", "candidate", "gain"
	if less.cut == 0 || 0 < more.cut && more.cut < less.cut {
		less, more, name, other, as = more, less, other, name, "loss"
	}
	if n := less.cut; 0 < n && n < k && n != more.cut && more.most > n {
		depth, lower := fmt.Sprintf("-k is %d", k), fmt.Sprintf(", or give -k %d,", n)
		if opt.metric != "" { // a lower depth would hide what the other finds below it (D123)
			depth, lower = "-metric is "+opt.metric, ","
		}
		return fmt.Sprintf("the %s run was cut at %d documents a query, the %s run has up to %d, and %s: what the %[3]s run lists below place %[2]d counts as a %[6]s; save at least %[7]d in both%[8]s unless the shorter is all that its search finds", name, n, other, more.most, depth, as, k, lower), nil
	}
	n := runs[short].cut
	if n < k || most <= n {
		return "", nil
	}
	const why = "documents with equal scores change places where a run holds more of them"
	ways := fmt.Sprintf("save as many in every run, or only the first %d of each", n)
	switch again := first(n); {
	case again.Verdict != rep.Verdict:
		return "", fmt.Errorf("%s is cut at %d documents a query where another run holds more, and the verdict turns on that: %q as they are, %q with the first %d of each; %s, so %s", paths[short], n, rep.Verdict, again.Verdict, n, why, ways)
	case again.summary != rep.summary:
		return fmt.Sprintf("%s is cut at %d documents a query where another run holds more, which moves the scores and not the verdict; %s: %s", paths[short], n, why, ways), nil
	}
	return "", nil
}

// fell returns the relevant documents of base, a query's top k in the baseline,
// that stand lower in the candidate, whose places has those that it holds.
func fell(judged map[string]int, base []eval.Hit, places map[string]int) []moved {
	out := []moved{}
	for i, h := range base {
		if to, held := places[h.DocID]; judged[h.DocID] > 0 && (!held || to > i+1) {
			out = append(out, moved{h.DocID, judged[h.DocID], i + 1, to})
		}
	}
	return out
}

// byHits is the hint on the answer to an _msearch at path that was taken in the order
// of its hits (D135).
func byHits(path string, queries eval.Queries) string {
	return fmt.Sprintf("%s: in %d of its %d queries a hit has a higher score than one before it, as with sort, so every query has the order of its hits", path, queries.ByHits, len(queries.IDs))
}

// whichOrder is the way out of the two errors on ranks that say another order than
// the scores. It goes by what users see: to who reranks, the scores that the first
// search left seem right too, and sorting by them undoes the reranker (D135).
const whichOrder = "the gate orders a run by score. If users see the order of the ranks, as after a reranker, write minus the rank as the score. Write 0 as the rank only if users see the order of the scores, and list the documents in that order"

// readRun reads the run at path and returns it with the queries that the answer to
// an _msearch holds and the IDs of its queries that the qrels lack. A run that holds a query of the qrels under its
// ID without the leading zeros, or with a ".0", is an error (D086), and so is
// one that holds no query of the qrels, one whose score rises with the rank in
// most of its queries, and one whose lines all have the same score in most of
// its queries while their ranks differ: nDCG orders a run by score, so it
// would score a run of distances in reverse, and one ordered by its rank
// column alone by document ID. It is an error too where the ranks of some query say
// another order than its scores (D135).
func readRun(path string, qrels eval.Qrels, opt options, passage func(qid, doc, text string, place int)) (eval.Run, eval.Queries, []string, error) {
	// One pass over the file, since a pipe can be read only once.
	rise := rising{}
	var queries eval.Queries
	sent := func(q eval.Queries) { queries = q }
	run, err := read(path, func(r io.Reader) (eval.Run, error) { return eval.ReadRunEach(r, sent, rise.line, passage) })
	if err != nil {
		return nil, eval.Queries{}, nil, err
	}
	if n, of := ofAnother(qrels, run); len(queries.IDs) > 0 && n >= 3 && 100*n > 85*of {
		return nil, eval.Queries{}, nil, fmt.Errorf("%s: %d of %d answers hold more documents that the qrels list for another query than for their own: either its queries stand in another order than they were sent, or the search mostly finds what answers other queries; save them in the order sent, or, if they are, give the run as JSON with its query IDs, {\"q1\": {\"d1\": 0.9}}, which is not checked for this", path, n, of)
	}
	lacks, others := missing(qrels, run), missing(run, qrels)
	forms, renamed := map[string]string{}, map[string]string{}
	for _, id := range others {
		forms[number(id)] = id
	}
	for _, qid := range lacks {
		if id, ok := forms[number(qid)]; ok {
			renamed[qid] = id
		}
	}
	if err := cmp.Or(
		anotherForm(path, "queries", "if both are queries of yours, run %[1]s too, or, if it was run and found nothing, write the line \"%[1]s Q0 none 1 0 none\", or \"%[1]s\": {} in JSON, into the run", renamed),
		anotherForm(path, "judged documents", "if both are documents of yours, judge %[2]s too, with the grade 0 in the qrels where it is not relevant", renamedDocuments(qrels, run))); err != nil {
		return nil, eval.Queries{}, nil, err
	}
	if qrels != nil && len(lacks) == len(qrels) {
		such := ""
		if len(others) > 0 {
			such = fmt.Sprintf(", which has %s where the qrels have %s", others[0], lacks[0])
		}
		return nil, eval.Queries{}, nil, fmt.Errorf("%s shares no query ID with the qrels%s", path, such)
	}
	n := rise.count()
	if 2*n > len(run) {
		return nil, eval.Queries{}, nil, fmt.Errorf("%s: the score rises with the rank in %d of its %d queries, as a distance does; for a distance, write the negated distance; %s", path, n, len(run), whichOrder)
	}
	if n := rise.tied(); 2*n > len(run) {
		return nil, eval.Queries{}, nil, fmt.Errorf("%s: in %d of its %d queries every line has the same score and the order is in the rank column, or in a JSON file's own order, alone; the gate, like trec_eval, orders a run by score, so write a score that falls with the rank, such as the negated rank", path, n, len(run))
	}
	if n, such := rise.contradicted(run, opt); n > 0 {
		return nil, eval.Queries{}, nil, fmt.Errorf("%s: in %d of its %d queries a document has a higher score than one at an earlier rank: %s; %s", path, n, len(run), such, whichOrder)
	}
	return run, queries, others, nil
}

// ofAnother returns how many queries of the qrels have more documents in the top
// 10 of run that the qrels list for one other query than for the query itself, and
// how many have a document there that they list for any (D104).
func ofAnother(qrels eval.Qrels, run eval.Run) (n, of int) {
	queries := map[string][]string{}
	for qid, judged := range qrels {
		for doc := range judged {
			queries[doc] = append(queries[doc], qid)
		}
	}
	for qid := range qrels {
		held, most := map[string]int{}, 0
		for _, h := range eval.Ranked(run[qid])[:min(10, len(run[qid]))] {
			for _, q := range queries[h.DocID] {
				held[q]++
				most = max(most, held[q])
			}
		}
		n, of = n+min(most-held[qid], 1), of+min(most, 1) // most is held[qid] or more
	}
	return n, of
}

// number is id as it is written once it was read as a number: without its
// leading zeros and a ".0" after it.
func number(id string) string {
	return cmp.Or(strings.TrimLeft(strings.TrimSuffix(id, ".0"), "0"), "0")
}

// anotherForm returns the error of the run at path that holds IDs of the
// qrels, of the given kind, under the other forms that renamed has for them,
// or nil if it is empty. wayOut says what to do where both forms are IDs, %[1]s
// the qrels' and %[2]s the run's.
func anotherForm(path, kind, wayOut string, renamed map[string]string) error {
	if len(renamed) == 0 {
		return nil
	}
	id := slices.Min(slices.Collect(maps.Keys(renamed)))
	return fmt.Errorf("%s writes the IDs of %d of the qrels' %s in another way, such as %s where the qrels have %s: an ID read as a number loses its leading zeros or gains a .0; keep the IDs as text in every file, as dtype=str does in pandas; %s",
		path, len(renamed), kind, renamed[id], id, fmt.Sprintf(wayOut, id, renamed[id]))
}

// renamedDocuments returns the judged documents that run holds, for the
// query that judges them, under another ID with the same number, and that ID,
// or nil when they are no sign of IDs read as numbers (D086). A catalog may
// hold both 12 and 012, and the qrels list few of its documents, so it takes 3
// such documents, and the run must hold none of them as the qrels write it, for
// any query, nor any other judged document that a number would write otherwise.
// Nor may the qrels judge two forms of a number, for one query or for two, since
// both are then documents.
func renamedDocuments(qrels eval.Qrels, run eval.Run) map[string]string {
	renamed := map[string]string{}
	for qid, judged := range qrels {
		forms := map[string]string{}
		for doc := range judged {
			if _, both := forms[number(doc)]; both {
				return nil
			}
			forms[number(doc)] = doc
		}
		for _, h := range run[qid] {
			if _, listed := judged[h.DocID]; listed {
				continue
			}
			if doc, ok := forms[number(h.DocID)]; ok {
				renamed[doc] = h.DocID
			}
		}
	}
	if len(renamed) < 3 {
		return nil
	}
	written, form := map[string]bool{}, map[string]bool{}
	for _, hits := range run {
		for _, h := range hits {
			written[h.DocID] = true
		}
	}
	for _, id := range renamed {
		form[id] = true
	}
	for _, judged := range qrels {
		for doc := range judged {
			if form[doc] || written[doc] && (renamed[doc] != "" || doc != number(doc)) {
				return nil
			}
		}
	}
	return renamed
}

// rising holds, by query of a TREC run, the ends of its lines.
type rising map[string]*ends

// ends holds the rank and score of a query's first line of the lowest rank
// and of its last line of the highest rank, so that lines of equal rank, such
// as a tool that writes 0 on every line gives, are taken in file order. When
// a rank is no integer, the query is taken in file order alone, from its
// first line's score to its last line's. A query taken in file order, its
// ranks all equal or not all integers, rises only if no line's score is
// below the line's before it, fell false, since a run of scores may list a
// query's lines in any order. varied is whether a line's score differs from
// the first line's. ordered is whether a line's rank differs from the first
// line's, and noRank whether one is no whole number: here 1.0 is the rank 1,
// as a table whose rank column became floating point writes it.
type ends struct {
	low, high              int
	lowScore, highScore    float64
	first, last            float64
	unranked, fell, varied bool
	firstRank              float64
	ordered, noRank        bool
	ranks                  []float64 // of each line, or none for the places of a JSON file
}

// line takes a line of the run.
func (q rising) line(qid, rank string, score float64) {
	r, err := strconv.Atoi(rank)
	whole, werr := strconv.ParseFloat(rank, 64)
	e := q[qid]
	if e == nil {
		e = &ends{low: r, high: r, lowScore: score, highScore: score, first: score, last: score, firstRank: whole}
		q[qid] = e
	}
	e.ordered = e.ordered || whole != e.firstRank
	e.noRank = e.noRank || werr != nil || whole != math.Trunc(whole)
	if !strings.HasSuffix(rank, ".") {
		e.ranks = append(e.ranks, whole)
	}
	e.fell = e.fell || score < e.last
	e.varied = e.varied || score != e.first
	e.last, e.unranked = score, e.unranked || err != nil
	switch {
	case r < e.low:
		e.low, e.lowScore = r, score
	case r >= e.high:
		e.high, e.highScore = r, score
	}
}

// count returns the number of queries whose top line has a lower score than
// their bottom line.
func (q rising) count() int {
	n := 0
	for _, e := range q {
		top, bottom := e.lowScore, e.highScore
		if e.unranked {
			top, bottom = e.first, e.last
		}
		if e.fell && (e.unranked || e.low == e.high) {
			continue
		}
		if top < bottom {
			n++
		}
	}
	return n
}

// tied returns the number of queries whose lines all have the same score
// and whose ranks are whole numbers, written 1 or 1.0, that are not all the
// same.
func (q rising) tied() int {
	n := 0
	for _, e := range q {
		if !e.varied && !e.noRank && e.ordered {
			n++
		}
	}
	return n
}

// contradicted returns how many queries of run, whose lines q has taken, have a
// document with a higher score than one of an earlier rank, and the two documents of
// the first such query in ID order. A query with a rank that is no whole number, or
// with one twice, has no ranks and does not count (D135).
func (q rising) contradicted(run eval.Run, opt options) (n int, such string) {
	for _, qid := range slices.Sorted(maps.Keys(q)) {
		hits, ranks := run[qid], q[qid].ranks
		if q[qid].noRank || len(ranks) != len(hits) {
			continue
		}
		order := make([]int, len(hits))
		for i := range order {
			order[i] = i
		}
		slices.SortFunc(order, func(a, b int) int { return cmp.Compare(ranks[a], ranks[b]) })
		low, pair, twice := order[0], "", false
		for i, at := range order[1:] {
			twice = twice || ranks[at] == ranks[order[i]]
			if pair == "" && hits[at].Score > hits[low].Score {
				pair = fmt.Sprintf("query %s has %s at rank %g with the score %g and %s at rank %g with %g", opt.query(qid), hits[low].DocID, ranks[low], hits[low].Score, hits[at].DocID, ranks[at], hits[at].Score)
			}
			if hits[at].Score < hits[low].Score {
				low = at
			}
		}
		if pair != "" && !twice {
			n, such = n+1, cmp.Or(such, pair)
		}
	}
	return n, such
}

// read parses the file at path, decompressed if it starts with gzip's magic
// bytes and past a leading UTF-8 byte order mark, naming it in a parse error
// or in gzip's. A file that starts with bzip2's, xz's or zstd's magic bytes
// is an error that names the format, and so is one in UTF-16, which starts
// with its byte order mark or has every other byte 0 in its first line.
func read[T any](path string, parse func(io.Reader) (T, error)) (T, error) {
	var zero T
	f, err := os.Open(path)
	if err != nil {
		return zero, err
	}
	defer f.Close() //nolint:errcheck // read-only
	r := bufio.NewReader(f)
	var gz *gzipRead
	if head, err := r.Peek(2); err == nil && string(head) == "\x1f\x8b" {
		z, err := gzip.NewReader(r)
		if err != nil {
			return zero, fmt.Errorf("%s: %w", path, err)
		}
		gz = &gzipRead{Reader: z}
		r = bufio.NewReader(gz)
	}
	head, _ := r.Peek(512) //nolint:errcheck // a short file gives what it holds, and the parser meets its error
	if format := compressed(head); format != "" {
		return zero, fmt.Errorf("%s is compressed with %s, which the gate does not read; decompress it, or compress it with gzip", path, format)
	}
	if bytes.HasPrefix(head, []byte("\xff\xfe")) || bytes.HasPrefix(head, []byte("\xfe\xff")) || utf16NoBOM(head) {
		return zero, fmt.Errorf("%s is in UTF-16; save it as UTF-8, as with Out-File -Encoding utf8 in Windows PowerShell", path)
	}
	v, err := parse(eval.SkipBOM(r))
	if gz != nil && gz.err != nil {
		err = gz.err
	}
	if err != nil {
		return v, fmt.Errorf("%s: %w", path, err)
	}
	return v, nil
}

// compressed names the format of a file that starts with head, bzip2, xz or
// zstd, by its magic bytes, or returns "".
func compressed(head []byte) string {
	switch {
	case len(head) >= 10 && string(head[:3]) == "BZh" && head[3] >= '1' && head[3] <= '9' && string(head[4:10]) == "1AY&SY":
		return "bzip2"
	case bytes.HasPrefix(head, []byte("\xfd7zXZ\x00")):
		return "xz"
	case bytes.HasPrefix(head, []byte("\x28\xb5\x2f\xfd")):
		return "zstd"
	}
	return ""
}

// utf16NoBOM reports whether the first line of head, a file's first bytes,
// is UTF-16 text without a byte order mark: every other byte 0, the even
// ones or the odd ones.
func utf16NoBOM(head []byte) bool {
	if i := bytes.IndexByte(head, '\n'); i >= 0 {
		head = head[:i]
	}
	for odd := range 2 {
		zero := len(head) >= 2
		for i := odd; i < len(head) && zero; i += 2 {
			zero = head[i] == 0
		}
		if zero {
			return true
		}
	}
	return false
}

// gzipRead keeps the error of a gzip stream, such as the unexpected EOF of a
// file cut short, which a parser would otherwise hide behind an error on the
// line the cut ends.
type gzipRead struct {
	*gzip.Reader
	err error
}

func (g *gzipRead) Read(p []byte) (int, error) {
	n, err := g.Reader.Read(p)
	if err != nil && !errors.Is(err, io.EOF) {
		g.err = err
	}
	return n, err
}

// readGroups reads "qid<TAB>group" lines into the query IDs of each group.
// Spaces around a group's name do not count. A query may belong to several
// groups; every query must be in the qrels.
func readGroups(r io.Reader, qrels eval.Qrels) (map[string][]string, error) {
	groups, seen := map[string][]string{}, map[[2]string]bool{}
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
		name := strings.TrimSpace(f[1])
		if seen[[2]string{name, f[0]}] {
			return nil, fmt.Errorf("groups line %d: query %s listed twice in group %s", n, f[0], name)
		}
		seen[[2]string{name, f[0]}] = true
		groups[name] = append(groups[name], f[0])
	}
	if len(groups) == 0 && sc.Err() == nil {
		return nil, errors.New("the file holds no group, so -groups would judge nothing")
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
	if len(must) == 0 && sc.Err() == nil {
		return nil, errors.New("the file holds no query, so -must would judge nothing")
	}
	return must, sc.Err()
}

// unjudgedShare is the share of top, a query's top k, that the qrels do not
// list, whatever the grade, as ir-measures' Judged@k counts it.
func unjudgedShare(judged map[string]int, top []eval.Hit) float64 {
	n := 0
	for _, h := range top {
		if _, ok := judged[h.DocID]; !ok {
			n++
		}
	}
	return float64(n) / float64(len(top))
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

// missing returns, in ID order, the queries of qrels that run does not hold,
// or those of a run that the qrels do not.
func missing[A, B any](qrels map[string]A, run map[string]B) []string {
	out := []string{}
	for _, qid := range slices.Sorted(maps.Keys(qrels)) {
		if _, ok := run[qid]; !ok {
			out = append(out, qid)
		}
	}
	return out
}

// unanswered returns, in ID order, the queries of qrels for which run, cut to
// its top k, holds no document: those it lacks and those whose only line is
// the document "none".
func unanswered(qrels eval.Qrels, run eval.Run) []string {
	return slices.DeleteFunc(slices.Sorted(maps.Keys(qrels)), func(qid string) bool { return len(run[qid]) > 0 })
}

// lacking returns, in ID order, the queries of qrels with a relevant
// document that run lacks and held has documents for. A query with none
// scores 0 in every run, so its absence hides nothing.
func lacking(qrels eval.Qrels, run, held eval.Run) []string {
	return slices.DeleteFunc(missing(qrels, run), func(qid string) bool { return len(held[qid]) == 0 || !relevant(qrels[qid]) })
}

// lacksQueries is the error of the run at path, of the search that system
// names, which lacks queries that the run at held has. The queries it was never
// run on come first: the line of no result would score them 0 there and favour
// the candidate (D090).
func (o options) lacksQueries(path, held, system string, lacks []string) error {
	return fmt.Errorf("%s lacks %d queries of the qrels that %s holds: %s; if %s was never run on them, as when they are new to the qrels or its run was cut short, run it on them and add the results; only for a query that it was run on and found nothing for, write the line \"%[6]s Q0 none 1 0 none\", or \"%[6]s\": {} in JSON, which scores it 0",
		path, len(lacks), held, o.queries(lacks), system, lacks[0])
}

// listed joins the first n IDs, and says how many more there are.
func listed(ids []string, n int) string {
	if len(ids) <= n {
		return strings.Join(ids, ", ")
	}
	return fmt.Sprintf("%s and %d more", strings.Join(ids[:n], ", "), len(ids)-n)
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

// worseByDrop reports whether a query that scores cand in one run and base
// in another is worse by at least drop, at the printed precision, or lost all.
func worseByDrop(base, cand, drop float64) bool {
	if drop == lostAll {
		return base > 0 && cand == 0
	}
	b, c := printed(base), printed(cand)
	return c < b && b-c >= printed(drop)
}

// baselines are the runs of -baseline, given more than once: their paths and
// their scores by query, in ID order.
type baselines struct {
	paths  []string
	scores [][]float64
}

// of returns the runs with the scores of the queries at the indices in alone.
func (b *baselines) of(in []int) *baselines {
	if b == nil {
		return nil
	}
	sub := &baselines{paths: b.paths}
	for _, s := range b.scores {
		var kept []float64
		for _, i := range in {
			kept = append(kept, s[i])
		}
		sub.scores = append(sub.scores, kept)
	}
	return sub
}

// floor returns the most queries worse by at least drop from one run to
// another over every ordered pair of the runs, and the most negative change in
// the mean, each with the first pair, in the order of paths, that has it, or
// nil without runs.
func (b *baselines) floor(drop float64) *floor {
	if b == nil {
		return nil
	}
	paths, scores := b.paths, b.scores
	fl := &floor{WorseByDrop: -1, Change: math.Inf(1)}
	means := make([]float64, len(scores))
	for i, s := range scores {
		for _, v := range s {
			means[i] += v
		}
		means[i] /= float64(len(s))
	}
	for i := range scores {
		for j := range scores {
			if i == j {
				continue
			}
			n := 0
			for q := range scores[i] {
				if worseByDrop(scores[i][q], scores[j][q], drop) {
					n++
				}
			}
			if n > fl.WorseByDrop {
				fl.WorseByDrop, fl.From, fl.To = n, paths[i], paths[j]
			}
			if c := difference(means[i], means[j]); c < fl.Change {
				fl.Change, fl.ChangeFrom, fl.ChangeTo = c, paths[i], paths[j]
			}
		}
	}
	return fl
}

// difference is the change from one mean to another, and 0 where they differ by no more
// than sums of the same numbers do that are taken in another order.
func difference(from, to float64) float64 {
	if d := to - from; math.Abs(d) > 1e-12 {
		return d
	}
	return 0
}

// summarize computes the summary of pairs, which are in query ID order, with
// the interval that leaves the probability tail on each side. With Recall most
// queries do not change, and the t interval of a few that do is too narrow: with
// none it is a point, whatever the number of queries. The interval is then that of
// two more queries, one that lost all it had and one that gained as much, which is
// Bonett and Price's for paired shares where each query has one relevant document
// (D105). They have the highest Recall of a query in the baseline, the most that one
// can lose, or 1 where it found nothing at all (D113).
func summarize(pairs []pair, drop, tail float64) summary {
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
			if worseByDrop(p.Candidate, p.Baseline, drop) {
				s.BetterByDrop++
			}
		case c == b:
			s.Equal++
		default:
			s.Worse++
			if worseByDrop(p.Baseline, p.Candidate, drop) {
				s.WorseByDrop++
			}
		}
	}
	n := float64(len(pairs))
	s.Baseline, s.Candidate = s.Baseline/n, s.Candidate/n
	s.Change = difference(s.Baseline, s.Candidate)
	// The paired t interval within [-1, 1], the range of a change in nDCG@k,
	// which is the interval of one query.
	s.Interval = [2]float64{-1, 1}
	if drop == lostAll {
		size := slices.Max(base)
		if size == 0 {
			size = 1
		}
		base, cand = append(base, size, 0), append(cand, 0, size)
	}
	if len(pairs) > 1 {
		lo, hi := eval.PairedTInterval(cand, base, tail)
		s.Interval, s.half = [2]float64{max(lo, -1), min(hi, 1)}, (hi-lo)/2
	}
	s.SignTestP = eval.SignTestP(s.WorseByDrop, s.WorseByDrop+s.BetterByDrop)
	return s
}

// failures returns a sentence for each rule, on the large drops by the sign
// test and on the mean, that the queries of s fail at the one-sided level p,
// which s.Interval has, and past the rebuild floor fl of these queries if it
// is not nil. With -max-drops, which counts the drops over the whole, the mean
// alone judges.
func (s summary) failures(p float64, fl *floor, opt options) []string {
	var out []string
	if !opt.countRule && s.SignTestP <= p && !s.within(fl) {
		say := opt.phrases()
		f := fmt.Sprintf("searches that %s: %d, against %d %s", say.failure, s.WorseByDrop, s.BetterByDrop, say.others)
		if fl != nil {
			f += fmt.Sprintf(", and more than the rebuild floor %d", fl.WorseByDrop)
		}
		if say.scale != "" {
			f += "; each lost or gained" + say.scale
		}
		out = append(out, f+fmt.Sprintf(" (sign test, p %.3g, at most %.3g)", s.SignTestP, p))
	}
	lowest, by := s.lowest(fl, opt)
	if s.Interval[1] < lowest-1e-9 { // equal changes give a point, which the arithmetic rounds
		f := fmt.Sprintf("the average search got worse: from %.4f to %.4f on %s's scale from 0 to 1, a change of %+.4f whose %.4g%% interval ends at %+.4f, below %.4g%s",
			s.Baseline, s.Candidate, opt.measure(), s.Change, 100-200*p, s.Interval[1], lowest, by)
		if accepted, _ := s.accepted(fl, opt); printed(s.Interval[0]) >= -printed(accepted) {
			f += fmt.Sprintf("; -max-loss %s accepts a loss this small", opt.maxLoss.text)
		}
		out = append(out, f)
	}
	return out
}

// lowest is the line below which the whole interval of the change fails the
// candidate, and what set it: 0, or minus the loss of -max-loss, or the change
// of the rebuild floor fl where that is lower.
func (s summary) lowest(fl *floor, opt options) (float64, string) {
	line, by := 0.0, ""
	if opt.maxLoss.given {
		line, by = 0-opt.maxLoss.of(s.Baseline), " (-max-loss)"
	}
	if fl != nil && fl.Change < line {
		line, by = fl.Change, " (the rebuild floor's change)"
	}
	return line, by
}

// accepted is the loss in the mean that a pass has to rule out, and what set
// it: that of -max-loss, or the rebuild floor's where that is larger.
func (s summary) accepted(fl *floor, opt options) (float64, string) {
	l := opt.maxLoss
	most, by := l.of(s.Baseline), "-max-loss "+l.text
	if l.share {
		by += fmt.Sprintf(" of %.4f", s.Baseline)
	}
	if !l.given {
		by = fmt.Sprintf("%s of %.4f, the default of -max-loss", l.text, s.Baseline)
	}
	if fl != nil && -fl.Change > most {
		most, by = -fl.Change, "the rebuild floor's change"
	}
	return most, by
}

// moreQueries is about how many more queries would settle the verdict, if they
// are like those of s: with as many as make half the interval's width the
// distance from the change to the line that it reaches first, -accepted for a
// pass or lowest for a failure, half of all tries would fall short, so it is
// twice that number, less those that s has, rounded up to two digits and at most
// a million (D095).
func (s summary) moreQueries(accepted, lowest float64) int {
	distance := max(s.Change+accepted, lowest-s.Change)
	n, ratio := float64(s.Queries), s.half/distance
	more := min(max(float64(2*n*ratio*ratio)-n, 1), 1e6)
	unit := math.Pow(10, max(math.Ceil(math.Log10(more))-2, 0))
	return int(math.Ceil(more/unit) * unit)
}

// within reports whether the queries worse by at least -drop are no more than
// the rebuild floor fl, where there is one.
func (s summary) within(fl *floor) bool { return fl != nil && s.WorseByDrop <= fl.WorseByDrop }

// tooFew reports whether even a sign test in which all of n queries drop stays
// above the level p.
func tooFew(n int, p float64) bool { return eval.SignTestP(n, n) > p }

// judgeGroup returns the group of pairs, which are in query ID order, judged
// as one of n groups that share the level, and the sentences of its failures.
// A sign test in which every query drops has the lowest p-value that a test
// of the queries' signs can give, so a group fails only when that one could,
// however small the t interval of a few equal changes is.
func judgeGroup(name string, pairs []pair, n int, fl *floor, opt options) (group, []string) {
	p := level / float64(n)
	judge := func(pairs []pair) (summary, []string) {
		s := summarize(pairs, opt.drop, p)
		if tooFew(len(pairs), p) {
			return s, nil
		}
		return s, s.failures(p, fl, opt)
	}
	s, failures := judge(pairs)
	zero := slices.Clone(pairs)
	for i := range zero {
		zero[i].Candidate = 0
	}
	_, broken := judge(zero)
	if len(failures) > 0 {
		if worst := named(worse(pairs), opt); worst != "" {
			failures[len(failures)-1] += "; the worst of the group: " + worst
		}
	}
	return group{name, s, fl, len(broken) > 0, len(failures) == 0}, failures
}

// worse returns the queries of pairs that are worse in the candidate, the
// largest drop first.
func worse(pairs []pair) []regression {
	out := []regression{}
	for _, p := range pairs {
		if printed(p.Candidate) < printed(p.Baseline) {
			out = append(out, regression{QID: p.QID, Baseline: p.Baseline, Candidate: p.Candidate, Change: p.Candidate - p.Baseline})
		}
	}
	slices.SortStableFunc(out, func(a, b regression) int { return cmp.Compare(a.Change, b.Change) })
	return out
}

// named joins the first five of rs, each with its text, where opt has it, and its
// scores in the two runs.
func named(rs []regression, opt options) string {
	var out []string
	for _, r := range rs[:min(5, len(rs))] {
		out = append(out, fmt.Sprintf("%s %.4f to %.4f", opt.query(r.QID), r.Baseline, r.Candidate))
	}
	return strings.Join(out, ", ")
}

// compare summarizes the pairs overall and by group, lists the worst
// regressions and applies the fail rules, with the queries the candidate's
// run lacks, in ID order, and the runs of rebuilds if they are not nil.
func compare(pairs []pair, groups map[string][]string, mustLost, lacks []string, rebuilds *baselines, opt options) report {
	pairs = slices.SortedFunc(slices.Values(pairs), func(a, b pair) int { return strings.Compare(a.QID, b.QID) })
	fl, say := rebuilds.floor(opt.drop), opt.phrases()
	rep := report{opt: opt, Metric: opt.metric, K: opt.k, Drop: opt.drop, MaxDrops: opt.maxDrops, DropRule: "sign-test", RebuildFloor: fl, summary: summarize(pairs, opt.drop, level),
		Groups: []group{}, MustLost: []string{}, ToJudge: []unseen{}, Failures: []string{}}
	rep.Worst = worse(pairs)
	rep.Worst = rep.Worst[:min(opt.worst, len(rep.Worst))]
	if len(mustLost) > 0 {
		rep.MustLost = mustLost
		rep.Failures = append(rep.Failures, fmt.Sprintf("searches of -must with no relevant document left in the top %d: %d, %s", opt.k, len(mustLost), opt.queries(mustLost)))
	}
	if opt.countRule {
		rep.DropRule = "max-drops"
		allowed, by := opt.maxDrops, "-max-drops"
		if fl != nil && fl.WorseByDrop > allowed {
			allowed, by = fl.WorseByDrop, "the rebuild floor"
		}
		if rep.WorseByDrop > allowed {
			f := fmt.Sprintf("searches that %s: %d, more than %s %d", say.failure, rep.WorseByDrop, by, allowed)
			if say.scale != "" {
				f += "; each lost" + say.scale
			}
			rep.Failures = append(rep.Failures, f)
		}
	} else {
		// A query the candidate's run lacks is no change of ranking for the
		// sign test to weigh, and a run cut short lacks too few to fail it.
		var cut []string
		for _, p := range pairs {
			if _, ok := slices.BinarySearch(lacks, p.QID); ok && worseByDrop(p.Baseline, p.Candidate, opt.drop) {
				cut = append(cut, p.QID)
			}
		}
		if len(cut) > 0 {
			each := "scored" + say.scale
			if opt.metric != "" {
				each = fmt.Sprintf("had a relevant document in the top %d", opt.k)
			}
			f := fmt.Sprintf("searches that the candidate's run lacks, with good results in the baseline's: %d, %s; each %s; run them again if they were left out or the search failed; only where it ran and found nothing, write the line \"%[4]s Q0 none 1 0 none\", or \"%[4]s\": {} in JSON, which scores 0", len(cut), opt.queries(cut), each, cut[0])
			rep.Failures = append(rep.Failures, f)
		}
	}
	rep.Failures = append(rep.Failures, rep.failures(level, fl, opt)...)
	for _, name := range slices.Sorted(maps.Keys(groups)) {
		member := map[string]bool{}
		for _, qid := range groups[name] {
			member[qid] = true
		}
		var in []int
		var sub []pair
		for i, p := range pairs {
			if member[p.QID] {
				in, sub = append(in, i), append(sub, p)
			}
		}
		g, failures := judgeGroup(name, sub, len(groups), rebuilds.of(in).floor(opt.drop), opt)
		rep.Groups = append(rep.Groups, g)
		for _, f := range failures {
			rep.Failures = append(rep.Failures, "group "+name+": "+f)
		}
	}
	rep.MaxLoss, rep.accepted = rep.summary.accepted(fl, opt)
	switch {
	case len(rep.Failures) > 0:
		rep.Verdict = fail
	case tooFew(rep.Queries, level), rep.Baseline == 0 && rep.Candidate == 0:
		rep.Verdict = cannotTell
	case printed(rep.Interval[0]) < -printed(rep.MaxLoss):
		rep.Verdict = cannotTell
		if printed(rep.Change) >= -printed(rep.MaxLoss) {
			lowest, _ := rep.lowest(fl, opt)
			rep.MoreQueries = rep.moreQueries(rep.MaxLoss, lowest)
		}
	default:
		rep.Verdict = pass
	}
	rep.Pass = rep.Verdict == pass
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
// one for the unjudged shares, one for judged documents only, one for the
// sign test where it is the rule, one for each group, the missing queries,
// those the qrels lack, the first five of the report's worst queries and the
// relevant documents that fell in each, and the verdict with its reason.
func summaryText(rep report) string {
	var w strings.Builder
	end := rep.empty + rep.sheet.where(rep.opt.judge)
	notes := func() {
		for _, note := range []string{rep.note, rep.texts, rep.sheet.Note} {
			if note != "" {
				fmt.Fprintf(&w, "gate: %s\n", note)
			}
		}
	}
	hints := func() {
		// The action finds these lines by their start, which no other has (D138). The verdict
		// stands last, since the action shows the last line too (D139).
		for _, h := range rep.hints {
			fmt.Fprintln(&w, "gate hint:", h)
		}
	}
	if rep.Queries == 0 {
		notes()
		hints()
		fmt.Fprintf(&w, "gate: %s: nobody has judged a document yet%s\n", rep.Verdict, end)
		return w.String()
	}
	say := rep.opt.phrases()
	line := func(name string, s summary) {
		fmt.Fprintf(&w, "gate: %s%d queries, %s %.4f to %.4f, change %+.4f [%+.4f, %+.4f]; %d better, %d equal, %d worse, %d %s, %d %s\n",
			name, s.Queries, rep.opt.measure(), s.Baseline, s.Candidate, s.Change, s.Interval[0], s.Interval[1], s.Better, s.Equal, s.Worse, s.WorseByDrop, say.lost, s.BetterByDrop, say.gained)
	}
	line("", rep.summary)
	fmt.Fprintf(&w, "gate: unjudged share of the top %d: baseline %.4f, candidate %.4f\n", rep.K, rep.Unjudged.Baseline, rep.Unjudged.Candidate)
	j := rep.JudgedOnly
	fmt.Fprintf(&w, "gate: on judged documents only: %s %.4f to %.4f, change %+.4f [%+.4f, %+.4f]\n", rep.opt.measure(), j.Baseline, j.Candidate, j.Change, j.Interval[0], j.Interval[1])
	if rep.DropRule == "sign-test" {
		side := "above"
		if rep.SignTestP <= level {
			side = "at most"
		}
		fmt.Fprintf(&w, "gate: sign test of the %d queries %s against the %d %s: p %.3g, %s %g", rep.WorseByDrop, say.losers, rep.BetterByDrop, say.winners, rep.SignTestP, side, level)
		if rep.SignTestP <= level && rep.within(rep.RebuildFloor) {
			fmt.Fprintf(&w, ", but within the rebuild floor %d", rep.RebuildFloor.WorseByDrop)
		}
		fmt.Fprintln(&w)
	}
	if fl := rep.RebuildFloor; fl != nil {
		fmt.Fprintf(&w, "gate: rebuild floor %d queries %s, from %s to %s\n", fl.WorseByDrop, say.losers, fl.From, fl.To)
		fmt.Fprintf(&w, "gate: rebuild floor change in the mean %+.4f, from %s to %s\n", fl.Change, fl.ChangeFrom, fl.ChangeTo)
	}
	if n := float64(len(rep.Groups)); n > 0 {
		fmt.Fprintf(&w, "gate: groups: %g, each judged at p %.3g, %g shared over them, and shown with its %.4g%% interval\n", n, level/n, level, 100-200*level/n)
	}
	for _, g := range rep.Groups {
		line("group "+g.Name+": ", g.summary)
		if g.Pass && !g.FailsIfAllZero {
			fmt.Fprintf(&w, "gate: group %s would pass even if none of its %d queries found anything; give them to -must, which judges each alone\n", g.Name, g.Queries)
		}
	}
	for i, all := range [][]string{rep.MissingBaseline, rep.MissingCandidate} {
		name, unrun := []string{"baseline", "candidate"}[i], rep.unrun[i]
		if n := len(unrun); n > 0 {
			fmt.Fprintf(&w, "gate: %d queries missing from the %s run, scored 0: %s\n", n, name, rep.opt.queries(unrun))
		}
		none := slices.DeleteFunc(slices.Clone(all), func(qid string) bool { return slices.Contains(unrun, qid) })
		if n := len(none); n > 0 {
			fmt.Fprintf(&w, "gate: %d queries without a result in the %s run, scored 0: %s\n", n, name, rep.opt.queries(none))
		}
	}
	// A query taken out of the qrels shows here. Runs that hold more queries
	// than the qrels were not made for them, and the line would say so of every
	// release (D092).
	if n := len(rep.unknown); n > 0 && n <= rep.Queries {
		fmt.Fprintf(&w, "gate: %d queries of the runs are not in the qrels and do not count: %s\n", n, rep.opt.queries(rep.unknown))
	}
	if n := rep.recall; n.without+n.over > 0 {
		fmt.Fprintf(&w, "gate: %s can be at most %.4f here: %d queries have no relevant document in the qrels, and %d have more than %d\n", rep.opt.measure(), n.most, n.without, n.over, rep.K)
	}
	if n := rep.recall.short; n[0]+n[1] > 0 {
		fmt.Fprintf(&w, "gate: queries with fewer than %d results: %d in the baseline run, %d in the candidate's; what they leave out counts as not found\n", rep.K, n[0], n[1])
	}
	notes()
	if len(rep.Worst) > 0 {
		fmt.Fprintf(&w, "gate: worst queries: %s\n", named(rep.Worst, options{}))
	}
	for _, r := range rep.Worst[:min(5, len(rep.Worst))] {
		var docs []string
		for _, d := range r.Fell {
			to := "none"
			if d.To > 0 {
				to = strconv.Itoa(d.To)
			}
			docs = append(docs, fmt.Sprintf("%s from place %d to %s", d.Document, d.From, to))
		}
		fmt.Fprintf(&w, "gate: %s: relevant documents that fell: %s\n", rep.opt.query(r.QID), listed(docs, 3))
	}
	hints()
	for _, f := range rep.Failures {
		fmt.Fprintln(&w, "gate: fail:", f)
	}
	if rep.Verdict != fail {
		fmt.Fprintf(&w, "gate: %s: %s%s\n", rep.Verdict, reason(rep), end)
	}
	return w.String()
}

// reason says why the candidate passes or why the queries cannot tell: how many
// documents to judge, of which 300 settle about half of the better candidates at
// 100 queries (D100), where they may explain a loss beside the relevant ones that
// the candidate lost, which are nearly all where the search is broken; or the lower
// end of the interval beside the accepted loss, and what more queries would do
// once these documents are judged, or for a pass the group whose interval starts
// lowest, where that is below the whole's and below 0, and what the queries leave
// open where none got another document.
func reason(rep report) string {
	first := "judge them"
	if len(rep.ToJudge) > firstLook {
		first = fmt.Sprintf("judge the first %d", firstLook)
	}
	if rep.known > 0 {
		return fmt.Sprintf("the loss may come from documents that nobody has judged; the candidate's top %d lacks %d of the %d relevant ones in the baseline's; to_judge in the report lists %d: %s and gate again", rep.K, rep.lost, rep.known, len(rep.ToJudge), first)
	}
	if rep.Baseline == 0 && rep.Candidate == 0 {
		return fmt.Sprintf("neither run has a relevant document in its top %d, so there is nothing to compare; the IDs of the runs and of the qrels may not be the same ones: %s", rep.K, rep.ids)
	}
	if rep.oneSided != "" && rep.Verdict == cannotTell {
		return fmt.Sprintf("the pass may come from documents that nobody has judged and that count as not relevant: %s; judge all %d that to_judge in the report lists, then gate again", rep.oneSided, len(rep.ToJudge))
	}
	if tooFew(rep.Queries, level) {
		return fmt.Sprintf("%d queries are too few for a pass; judge 100 or more", rep.Queries)
	}
	same := ""
	if rep.same { // of n queries none changed, which happens in 5% of the draws where this share of all does (D121)
		same = fmt.Sprintf("the top %d of every query holds the same documents in both runs; with %d judged queries, up to %.1f%% of all queries may still get others (95%% confidence)", rep.K, rep.Queries, 100*(1-math.Pow(0.05, 1/float64(rep.Queries))))
		if rep.Metric != "" {
			return same
		}
		same = "; " + same
	}
	out := fmt.Sprintf("the average search changed by %+.4f, the 95%% interval reaches down to %+.4f, and a loss of at most %.4f is accepted (%s)", rep.Change, rep.Interval[0], rep.MaxLoss, rep.accepted)
	if rep.Metric != "" { // near a Recall of 1 a small loss is a large share of the misses (D106)
		missed := difference(rep.Baseline, rep.recall.most)
		out += fmt.Sprintf(", which lets the share missed rise from %.4f to %.4f", missed, missed+rep.MaxLoss)
	}
	if rep.Verdict == cannotTell {
		if n := len(rep.ToJudge); n > 0 {
			return out + fmt.Sprintf("; to_judge in the report lists %d documents that nobody has judged: %s and gate again before you add queries", n, first)
		}
		if rep.MoreQueries == 0 {
			return out + "; more judged queries like these would probably not pass it, so treat this as a failure"
		}
		return out + fmt.Sprintf("; about %d more judged queries like these would settle it either way", rep.MoreQueries)
	}
	low, inGroup := min(rep.Interval[0], 0), ""
	for _, g := range rep.Groups {
		if printed(g.Interval[0]) < printed(low) {
			low, inGroup = g.Interval[0], fmt.Sprintf("; in group %s the interval reaches down to %+.4f", g.Name, g.Interval[0])
		}
	}
	return out + inGroup + same
}
