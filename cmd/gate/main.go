// Command gate compares a candidate run with a baseline run on the same
// qrels, query by query, and fails the candidate when it is significantly
// worse on the mean, when its large losses significantly outnumber its large
// gains, or when it loses a query that must hold (D066, D082).
//
// Both runs are scored with nDCG@k as trec_eval -c scores them: a query of
// the qrels missing from a run scores 0 and is listed, and queries missing
// from the qrels are ignored. Two scores are equal when they print the same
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
// only, as trec_eval -J scores them.
//
// The candidate fails when a query of -must had a relevant document in the
// baseline's top k and has none in the candidate's, when the queries worse
// by at least -drop significantly outnumber those better by at least -drop,
// one-sided exact sign test with p at most 0.025 (D082), when its run lacks
// a query that scored at least -drop in the baseline, or when the upper end
// of the paired t 95% interval of the change in the mean is below
// -min-change (D079). With -max-drops, more than that many queries worse by
// at least -drop, those its run lacks among them, fail it in place of the
// sign test and of a missing query; -max-drops 0 is the default rule of
// gate-v0.1.0.
//
// -baseline may be given more than once: the first is the run serving now,
// with which the candidate is compared, and the others are runs of rebuilds
// of its index. The most queries worse by at least -drop from one of these
// runs to another, over every ordered pair, is the rebuild floor, and the
// candidate may have as many whatever the sign test gives, or with
// -max-drops as many as the larger of the floor and -max-drops; the upper
// end of its interval may be as low as the lower of -min-change and the most
// negative change in the mean from one of these runs to another (D071). A
// rebuild's run that lacks a query of the qrels with a relevant document
// that the first holds is an error, as is the first when it lacks one the
// candidate holds (D074).
//
// Qrels that judge no document relevant are an error. A run that shares no
// query ID with the qrels is an error, as is a run whose top k holds no
// document the qrels judge for any query, because its document IDs are not
// the qrels' or because it found none, and a run whose score rises with the
// rank in most of its queries, as a distance does, or whose lines all have
// the same score in most of its queries while their ranks differ, since nDCG
// orders a run by score. BEIR's qrels, a header line and three columns, read
// as TREC qrels with iteration 0. A file compressed with gzip reads as the
// file it holds, and one compressed with bzip2, xz or zstd, a file in UTF-16,
// a run or qrels file in JSON or CSV and two files joined that each start
// with a UTF-8 byte order mark are errors.
//
// Exit status: 0 when the candidate passes, 1 on an error such as a wrong or
// unreadable input, 2 when the candidate fails.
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

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func main() {
	os.Exit(gate(os.Args[1:], os.Stdout, os.Stderr))
}

// options are the measure's depth and the fail rules. countRule is whether
// -max-drops was given: maxDrops then bounds the queries worse by at least
// drop, which the sign test judges without it.
type options struct {
	k, worst, maxDrops int
	drop, minChange    float64
	countRule          bool
}

// signTestLevel is the highest p-value at which the sign test fails a
// candidate, one-sided as the upper end of a 95% interval is.
const signTestLevel = 0.025

func defaults() options {
	return options{k: 10, worst: 20, maxDrops: -1, drop: 0.5, minChange: 0}
}

// pair is one query's nDCG@k in the two runs.
type pair struct {
	QID                 string
	Baseline, Candidate float64
}

// summary holds the means of a set of queries, the change and its paired t
// 95% interval within [-1, 1], how many queries are better, equal and worse,
// and how many are worse and better by at least -drop.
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
// judged the queries worse by at least -drop, "sign-test" or "max-drops", and
// SignTestP the sign test's p-value under either.
type report struct {
	K            int     `json:"k"`
	Drop         float64 `json:"drop"`
	MaxDrops     int     `json:"max_drops"`
	DropRule     string  `json:"drop_rule"`
	SignTestP    float64 `json:"sign_test_p"`
	MinChange    float64 `json:"min_change"`
	RebuildFloor *floor  `json:"rebuild_floor,omitempty"`
	summary
	Unjudged         unjudged     `json:"unjudged"`
	JudgedOnly       judgedOnly   `json:"judged_only"`
	Groups           []group      `json:"groups"`
	Worst            []regression `json:"worst"`
	MissingBaseline  []string     `json:"missing_from_baseline"`
	MissingCandidate []string     `json:"missing_from_candidate"`
	MustLost         []string     `json:"must_lost"`
	Failures         []string     `json:"failures"`
	Pass             bool         `json:"pass"`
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
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(stderr, "Usage: gate -qrels file -baseline run [-baseline run]... -candidate run [flags]\n\n"+ //nolint:errcheck // help text; the exit status does not depend on it
			"Exit status: 0 when the candidate passes, 1 on an error such as a wrong or unreadable input, 2 when the candidate fails.\n\n"+
			"The default is less strict than gate-v0.1.0's, which failed a candidate on a single query worse by at least -drop; -max-drops 0 gives that rule.\n\nFlags:\n")
		fs.PrintDefaults()
	}
	opt := defaults()
	qrelsPath := fs.String("qrels", "", "TREC qrels file")
	var basePaths paths
	fs.Var(&basePaths, "baseline", "TREC run file of the baseline, the run serving now; given again, a run of a rebuild of its index, for the rebuild floor")
	candPath := fs.String("candidate", "", "TREC run file of the candidate")
	groupsPath := fs.String("groups", "", "file of query ID, tab, group name per line")
	mustPath := fs.String("must", "", "file of query IDs whose top k must keep a relevant document")
	out := fs.String("out", "", "file for the JSON report (default stdout)")
	fs.IntVar(&opt.k, "k", opt.k, "depth of nDCG")
	fs.IntVar(&opt.worst, "worst", opt.worst, "number of the worst regressions to list in the report; the summary lists the first five of them")
	fs.Float64Var(&opt.drop, "drop", opt.drop, "a drop in nDCG@k that counts as large")
	// As fs.IntVar reads a number, whose default -help would print as -1.
	fs.Func("max-drops", "fail on more than `N` queries worse by at least -drop; without it, fail when they significantly outnumber the queries better by at least -drop (one-sided exact sign test, p at most 0.025) or when the candidate's run lacks one that scored at least -drop in the baseline", func(v string) error {
		n, err := strconv.ParseInt(v, 0, strconv.IntSize)
		opt.maxDrops, opt.countRule = int(n), true
		return err
	})
	fs.Float64Var(&opt.minChange, "min-change", opt.minChange, "lowest upper end allowed for the paired t 95% interval of the change in the mean")
	version := fs.Bool("version", false, "print the gate's module version and exit")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	// The flag package stops at the first argument of no flag, as a shell
	// glob after -baseline gives, and would leave the rest unread.
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "gate: unexpected argument %s; give each run its own flag, as in -baseline serving.run -baseline rebuild-1.run\n", fs.Arg(0)) //nolint:errcheck // the exit status reports the error
		return 1
	}
	if *version {
		info, ok := debug.ReadBuildInfo()
		if !ok {
			fmt.Fprintln(stderr, "gate: no build information in the binary") //nolint:errcheck // the exit status reports the error
			return 1
		}
		if _, err := fmt.Fprintln(stdout, "gate", info.Main.Version); err != nil {
			return 1
		}
		return 0
	}
	rep, err := check(*qrelsPath, basePaths, *candPath, *groupsPath, *mustPath, opt)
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

// check reads the inputs, scores the runs and compares the candidate with
// the first baseline.
func check(qrelsPath string, basePaths []string, candPath, groupsPath, mustPath string, opt options) (report, error) {
	switch {
	case qrelsPath == "" || len(basePaths) == 0 || candPath == "":
		return report{}, errors.New("-qrels, -baseline and -candidate are required")
	case opt.k < 1:
		return report{}, fmt.Errorf("-k %d is below 1", opt.k)
	case opt.worst < 0:
		return report{}, fmt.Errorf("-worst %d is below 0", opt.worst)
	case opt.countRule && opt.maxDrops < 0:
		return report{}, fmt.Errorf("-max-drops %d is below 0", opt.maxDrops)
	case !(opt.drop > 0 && opt.drop <= 1):
		return report{}, fmt.Errorf("-drop %g is not in (0, 1]", opt.drop)
	case math.IsNaN(opt.minChange) || math.IsInf(opt.minChange, 0):
		return report{}, fmt.Errorf("-min-change %g is not finite", opt.minChange)
	}
	qrels, err := read(qrelsPath, eval.ReadQrels)
	if err != nil {
		return report{}, err
	}
	if len(qrels) == 0 {
		return report{}, fmt.Errorf("%s holds no query", qrelsPath)
	}
	qids := slices.Sorted(maps.Keys(qrels))
	if !slices.ContainsFunc(qids, func(qid string) bool { return relevant(qrels[qid]) }) {
		return report{}, fmt.Errorf("%s judges no document relevant: no grade is above 0, so every run would score 0 on every query", qrelsPath)
	}
	// cut keeps of the run read from path what the rules need, the top k of
	// each query of the qrels in trec_eval's order, so that a large run is
	// not held while the next is read. It returns them, their nDCG@k in the
	// order of qids, the same on judged documents only and their unjudged
	// share. A run whose top k holds a document the qrels judge for no query
	// is an error.
	cut := func(path string) (eval.Run, []float64, []float64, float64, error) {
		run, err := readRun(path, qrels)
		if err != nil {
			return nil, nil, nil, 0, err
		}
		top, s, sj, judged, unj := eval.Run{}, make([]float64, len(qids)), make([]float64, len(qids)), false, 0.0
		for i, qid := range qids {
			hits, ok := run[qid]
			if !ok {
				unj++
				continue
			}
			ranked := eval.Ranked(hits)
			top[qid] = slices.Clone(ranked[:min(opt.k, len(ranked))])
			s[i] = eval.NDCG(qrels[qid], top[qid], opt.k)
			sj[i] = eval.NDCG(qrels[qid], slices.DeleteFunc(ranked, func(h eval.Hit) bool {
				g, ok := qrels[qid][h.DocID]
				return !ok || g < 0
			}), opt.k)
			u := unjudgedShare(qrels[qid], top[qid])
			unj += u
			judged = judged || u < 1
		}
		if !judged {
			return nil, nil, nil, 0, fmt.Errorf("%s: no query's top %d holds a document the qrels judge: either its document IDs are not the qrels', or it found no judged document for any query", path, opt.k)
		}
		return top, s, sj, unj / float64(len(qids)), nil
	}
	var base eval.Run
	var baseScores [][]float64
	var baseJudged []float64
	var baseUnjudged float64
	for i, path := range basePaths {
		run, s, sj, u, err := cut(path)
		if err != nil {
			return report{}, err
		}
		if i == 0 {
			base, baseJudged, baseUnjudged = run, sj, u
		}
		if lacks := lacking(qrels, run, base); len(lacks) > 0 {
			return report{}, fmt.Errorf("%s lacks %d queries of the qrels that %s holds: %s", path, len(lacks), basePaths[0], listed(lacks, 5))
		}
		baseScores = append(baseScores, s)
	}
	cand, candScores, candJudged, candUnjudged, err := cut(candPath)
	if err != nil {
		return report{}, err
	}
	// A query the first baseline lacks would score 0 there, as in a run cut
	// short, and hide what the candidate loses on the others (D074).
	if lacks := lacking(qrels, base, cand); len(lacks) > 0 {
		return report{}, fmt.Errorf("%s lacks %d queries of the qrels that %s holds: %s; for a query the engine finds nothing for, write a line of a document the qrels do not judge, such as \"%s Q0 none 1 0 none\"",
			basePaths[0], len(lacks), candPath, listed(lacks, 5), lacks[0])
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
	var pairs, judgedPairs []pair
	for i, qid := range qids {
		pairs = append(pairs, pair{qid, baseScores[0][i], candScores[i]})
		judgedPairs = append(judgedPairs, pair{qid, baseJudged[i], candJudged[i]})
	}
	var fl *floor
	if len(basePaths) > 1 {
		fl = rebuildFloor(basePaths, baseScores, opt.drop)
	}
	lacks := missing(qrels, cand)
	rep := compare(pairs, groups, mustLost, lacks, fl, opt)
	rep.MissingBaseline, rep.MissingCandidate = missing(qrels, base), lacks
	rep.Unjudged = unjudged{baseUnjudged, candUnjudged}
	j := summarize(judgedPairs, opt.drop)
	rep.JudgedOnly = judgedOnly{j.Baseline, j.Candidate, j.Change, j.Interval}
	return rep, nil
}

// readRun reads the TREC run at path. A run that holds no query of the
// qrels is an error, and so is one whose score rises with the rank in most
// of its queries, or whose lines all have the same score in most of its
// queries while their ranks differ: nDCG orders a run by score, so it would
// score a run of distances in reverse, and one ordered by its rank column
// alone by document ID.
func readRun(path string, qrels eval.Qrels) (eval.Run, error) {
	// One pass over the file, since a pipe can be read only once.
	rise := rising{}
	run, err := read(path, func(r io.Reader) (eval.Run, error) { return eval.ReadRunEach(r, rise.line) })
	if err != nil {
		return nil, err
	}
	if len(missing(qrels, run)) == len(qrels) {
		return nil, fmt.Errorf("%s shares no query ID with the qrels", path)
	}
	n := rise.count()
	if 2*n > len(run) {
		return nil, fmt.Errorf("%s: the score rises with the rank in %d of its %d queries, as a distance does; write a score that falls with the rank, such as the negated distance", path, n, len(run))
	}
	if n := rise.tied(); 2*n > len(run) {
		return nil, fmt.Errorf("%s: in %d of its %d queries every line has the same score and the order is in the rank column alone; the gate, like trec_eval, orders a run by score, so write a score that falls with the rank, such as the negated rank", path, n, len(run))
	}
	return run, nil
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
// A query may belong to several groups; every query must be in the qrels.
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
		if seen[[2]string{f[1], f[0]}] {
			return nil, fmt.Errorf("groups line %d: query %s listed twice in group %s", n, f[0], f[1])
		}
		seen[[2]string{f[1], f[0]}] = true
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

// lacking returns, in ID order, the queries of qrels with a relevant
// document that run lacks and held holds. A query with none scores 0 in
// every run, so its absence hides nothing.
func lacking(qrels eval.Qrels, run, held eval.Run) []string {
	return slices.DeleteFunc(missing(qrels, run), func(qid string) bool {
		_, ok := held[qid]
		return !ok || !relevant(qrels[qid])
	})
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
// in another is worse by at least drop, at the printed precision.
func worseByDrop(base, cand, drop float64) bool {
	b, c := printed(base), printed(cand)
	return c < b && b-c >= printed(drop)
}

// rebuildFloor returns the most queries worse by at least drop from one run
// to another over every ordered pair of the runs, whose scores are by query
// in the same order, and the most negative change in the mean, each with the
// first pair, in the order of paths, that has it.
func rebuildFloor(paths []string, scores [][]float64, drop float64) *floor {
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
			if c := means[j] - means[i]; c < fl.Change {
				fl.Change, fl.ChangeFrom, fl.ChangeTo = c, paths[i], paths[j]
			}
		}
	}
	return fl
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
	s.Change = s.Candidate - s.Baseline
	// The paired t interval within [-1, 1], the range of a change in nDCG@k,
	// which is the interval of one query.
	s.Interval = [2]float64{-1, 1}
	if len(pairs) > 1 {
		lo, hi := eval.PairedTInterval(cand, base)
		s.Interval = [2]float64{max(lo, -1), min(hi, 1)}
	}
	return s
}

// compare summarizes the pairs overall and by group, lists the worst
// regressions and applies the fail rules, with the queries the candidate's
// run lacks, in ID order, and the rebuild floor fl if it is not nil.
func compare(pairs []pair, groups map[string][]string, mustLost, lacks []string, fl *floor, opt options) report {
	pairs = slices.SortedFunc(slices.Values(pairs), func(a, b pair) int { return strings.Compare(a.QID, b.QID) })
	rep := report{K: opt.k, Drop: opt.drop, MaxDrops: opt.maxDrops, MinChange: opt.minChange, RebuildFloor: fl, summary: summarize(pairs, opt.drop),
		Groups: []group{}, Worst: []regression{}, MustLost: []string{}, Failures: []string{}}
	for _, name := range slices.Sorted(maps.Keys(groups)) {
		in := map[string]bool{}
		for _, qid := range groups[name] {
			in[qid] = true
		}
		sub := slices.DeleteFunc(slices.Clone(pairs), func(p pair) bool { return !in[p.QID] })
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
	rep.DropRule, rep.SignTestP = "sign-test", eval.SignTestP(rep.WorseByDrop, rep.WorseByDrop+rep.BetterByDrop)
	if opt.countRule {
		rep.DropRule = "max-drops"
		allowed, by := opt.maxDrops, fmt.Sprintf("-max-drops %d", opt.maxDrops)
		if fl != nil && fl.WorseByDrop > allowed {
			allowed, by = fl.WorseByDrop, fmt.Sprintf("the rebuild floor %d", fl.WorseByDrop)
		}
		if rep.WorseByDrop > allowed {
			rep.Failures = append(rep.Failures, fmt.Sprintf("%d queries worse by at least %g, more than %s", rep.WorseByDrop, opt.drop, by))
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
			rep.Failures = append(rep.Failures, fmt.Sprintf("%d queries that scored at least %g in the baseline are missing from the candidate run: %s", len(cut), opt.drop, listed(cut, 5)))
		}
		if rep.SignTestP <= signTestLevel && !rep.withinFloor() {
			f := fmt.Sprintf("%d queries worse by at least %g significantly outnumber the %d better by as much", rep.WorseByDrop, opt.drop, rep.BetterByDrop)
			if fl != nil {
				f += fmt.Sprintf(" and are more than the rebuild floor %d", fl.WorseByDrop)
			}
			rep.Failures = append(rep.Failures, f)
		}
	}
	lowest, by := opt.minChange, fmt.Sprintf("-min-change %g", opt.minChange)
	if fl != nil && fl.Change < lowest {
		lowest, by = fl.Change, fmt.Sprintf("the rebuild floor's change %+.4f", fl.Change)
	}
	if rep.Interval[1] < lowest {
		rep.Failures = append(rep.Failures, fmt.Sprintf("the interval's upper end %+.4f is below %s", rep.Interval[1], by))
	}
	rep.Pass = len(rep.Failures) == 0
	return rep
}

// withinFloor reports whether the queries worse by at least -drop are no more
// than the rebuild floor, where there is one.
func (r report) withinFloor() bool {
	return r.RebuildFloor != nil && r.WorseByDrop <= r.RebuildFloor.WorseByDrop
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
// the first five of the report's worst queries, and the verdict.
func summaryText(rep report) string {
	var w strings.Builder
	line := func(name string, s summary) {
		fmt.Fprintf(&w, "gate: %s%d queries, nDCG@%d %.4f to %.4f, change %+.4f [%+.4f, %+.4f]; %d better, %d equal, %d worse, %d worse by at least %g, %d better by at least %g\n",
			name, s.Queries, rep.K, s.Baseline, s.Candidate, s.Change, s.Interval[0], s.Interval[1], s.Better, s.Equal, s.Worse, s.WorseByDrop, rep.Drop, s.BetterByDrop, rep.Drop)
	}
	line("", rep.summary)
	fmt.Fprintf(&w, "gate: unjudged share of the top %d: baseline %.4f, candidate %.4f\n", rep.K, rep.Unjudged.Baseline, rep.Unjudged.Candidate)
	j := rep.JudgedOnly
	fmt.Fprintf(&w, "gate: on judged documents only: nDCG@%d %.4f to %.4f, change %+.4f [%+.4f, %+.4f]\n", rep.K, j.Baseline, j.Candidate, j.Change, j.Interval[0], j.Interval[1])
	if rep.DropRule == "sign-test" {
		side := "above"
		if rep.SignTestP <= signTestLevel {
			side = "at most"
		}
		fmt.Fprintf(&w, "gate: sign test of the %d queries worse by at least %g against the %d better by as much: p %.3g, %s %g", rep.WorseByDrop, rep.Drop, rep.BetterByDrop, rep.SignTestP, side, signTestLevel)
		if rep.SignTestP <= signTestLevel && rep.withinFloor() {
			fmt.Fprintf(&w, ", but within the rebuild floor %d", rep.RebuildFloor.WorseByDrop)
		}
		fmt.Fprintln(&w)
	}
	if fl := rep.RebuildFloor; fl != nil {
		fmt.Fprintf(&w, "gate: rebuild floor %d queries worse by at least %g, from %s to %s\n", fl.WorseByDrop, rep.Drop, fl.From, fl.To)
		fmt.Fprintf(&w, "gate: rebuild floor change in the mean %+.4f, from %s to %s\n", fl.Change, fl.ChangeFrom, fl.ChangeTo)
	}
	for _, g := range rep.Groups {
		line("group "+g.Name+": ", g.summary)
	}
	if n := len(rep.MissingBaseline); n > 0 {
		fmt.Fprintf(&w, "gate: %d queries missing from the baseline run, scored 0\n", n)
	}
	if n := len(rep.MissingCandidate); n > 0 {
		fmt.Fprintf(&w, "gate: %d queries missing from the candidate run, scored 0\n", n)
	}
	if n := min(5, len(rep.Worst)); n > 0 {
		var worst []string
		for _, r := range rep.Worst[:n] {
			worst = append(worst, fmt.Sprintf("%s %.4f to %.4f", r.QID, r.Baseline, r.Candidate))
		}
		fmt.Fprintf(&w, "gate: worst queries: %s\n", strings.Join(worst, ", "))
	}
	for _, f := range rep.Failures {
		fmt.Fprintln(&w, "gate: fail:", f)
	}
	if rep.Pass {
		fmt.Fprintln(&w, "gate: pass")
	}
	return w.String()
}
