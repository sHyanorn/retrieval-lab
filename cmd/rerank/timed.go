package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/probe"
	"github.com/sHyanorn/retrieval-lab/internal/rerank"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
)

// errCheck reports timed queries whose tokens or nDCG@10 are not those of
// the committed per-query files.
var errCheck = errors.New("the timed reranking is not the one of the per-query files")

// checkTolerance bounds the difference of the timed queries' mean nDCG@10
// from the committed one, as rerank-check bounds it (D012's form).
const checkTolerance = 0.005

// timedQuery is one query's record of a pass: when it began after the
// pass's start, on which worker, and at each depth its tokens and the time
// to the logit of its k-th pair.
type timedQuery struct {
	qid    string
	worker int
	start  time.Duration
	tokens []int
	took   []time.Duration
	logits []float32
}

// depthSummary is the times of one depth over the pass's queries.
type depthSummary struct {
	K          int     `json:"k"`
	TokensMean float64 `json:"tokens_mean"`
	MeanS      float64 `json:"mean_s"`
	P50S       float64 `json:"p50_s"`
	P99S       float64 `json:"p99_s"`
	PerS       float64 `json:"queries_per_s"` // workers over the mean time
}

// depthCheck is one depth's comparison with the committed per-query file.
type depthCheck struct {
	K            int     `json:"k"`
	File         string  `json:"file"`
	TokensEqual  bool    `json:"tokens_equal"`
	NDCG10       float64 `json:"ndcg10"`
	NDCG10Before float64 `json:"ndcg10_committed"`
}

// timeRun is the command with -time (D069). It reranks the first c.queries
// test queries by the SHA-256 of their ID, c.threads at a time, each on one
// thread, over the candidates of its one first stage at its greatest depth
// in the stage's order, and records each query's tokens and its time to the
// logit of its k-th pair for each of the stage's depths k. Each worker first
// reranks the first query once, untimed. The texts are read before.
func timeRun(c config, stdout io.Writer, open func(config) (scorer, error)) error {
	if _, ok := rerank.Models[c.model]; !ok {
		return fmt.Errorf("unknown -model %q", c.model)
	}
	if len(c.firsts) != 1 || c.data == "" {
		return errors.New("-time takes one -first and -data")
	}
	if c.threads < 1 || c.queries < 0 {
		return fmt.Errorf("-threads %d and -queries %d, want at least 1 and 0", c.threads, c.queries)
	}
	sums, err := readSums(c.sums)
	if err != nil {
		return err
	}
	queries, err := beir.TestQueries(c.data)
	if err != nil {
		return err
	}
	qrels, err := beir.Qrels(c.data, "test")
	if err != nil {
		return err
	}
	f, err := parseFirst(c.firsts[0])
	if err != nil {
		return err
	}
	if err := f.read(sums, queries); err != nil {
		return err
	}
	ids := sample(queries, c.queries)
	if len(ids) == 0 {
		return errors.New("no test query to time")
	}
	kmax := f.depths[len(f.depths)-1]
	var pairs []pair
	for _, qid := range ids {
		for _, h := range f.candidates(qid, kmax) {
			pairs = append(pairs, pair{qid, h.DocID})
		}
	}
	docs, err := readDocs(c.data, pairs)
	if err != nil {
		return err
	}
	s, err := open(c)
	if err != nil {
		return err
	}
	if cl, ok := s.(io.Closer); ok {
		defer cl.Close() //nolint:errcheck // the session only reads
	}
	cpus, err := probe.Affinity(0)
	if err != nil {
		return err
	}
	rerankOne := func(qid string) (timedQuery, error) {
		t := timedQuery{qid: qid}
		var tokens int
		began := time.Now()
		for i, h := range f.candidates(qid, kmax) {
			ids, types := s.Pair(queries[qid], docs[h.DocID])
			v, err := s.Logit(ids, types)
			if err != nil {
				return t, err
			}
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return t, fmt.Errorf("query %s, document %s: logit %v", qid, h.DocID, v)
			}
			tokens += len(ids)
			t.logits = append(t.logits, v)
			if j := len(t.took); j < len(f.depths) && i+1 == f.depths[j] {
				t.took, t.tokens = append(t.took, time.Since(began)), append(t.tokens, tokens)
			}
		}
		// A query with fewer candidates than a depth reranks them all.
		for len(t.took) < len(f.depths) {
			t.took, t.tokens = append(t.took, time.Since(began)), append(t.tokens, tokens)
		}
		return t, nil
	}
	var warm sync.WaitGroup
	warmErr := make([]error, c.threads)
	for w := range c.threads {
		warm.Go(func() { _, warmErr[w] = rerankOne(ids[0]) })
	}
	warm.Wait()
	if err := errors.Join(warmErr...); err != nil {
		return err
	}

	root := probe.Root("/")
	before, err := probe.ReadCounters(root, cpus)
	if err != nil {
		return err
	}
	jobs := make(chan int)
	timed := make([]timedQuery, len(ids))
	errs := make([]error, c.threads)
	start := time.Now()
	go func() {
		defer close(jobs)
		for i := range ids {
			jobs <- i
		}
	}()
	var wg sync.WaitGroup
	for w := range c.threads {
		wg.Go(func() {
			for i := range jobs {
				at := time.Since(start)
				t, err := rerankOne(ids[i])
				if err != nil {
					errs[w] = err
					for range jobs { // drain, so the feeder ends
					}
					return
				}
				t.worker, t.start = w, at
				timed[i] = t
			}
		})
	}
	wg.Wait()
	wall := time.Since(start)
	if err := errors.Join(errs...); err != nil {
		return err
	}
	after, err := probe.ReadCounters(root, cpus)
	if err != nil {
		return err
	}
	steal, err := probe.Steal(before, after, cpus)
	if err != nil {
		return err
	}
	rss, err := peakRSS()
	if err != nil {
		return err
	}

	if err := writeTimes(c.timeOut, f.depths, timed); err != nil {
		return err
	}
	sum := map[string]any{
		"model": c.model, "first": filepath.Base(f.path), "first_sha256": f.sha, "queries": len(ids),
		"threads": c.threads, "cpus": probe.FormatList(cpus), "wall_s": wall.Seconds(),
		"depths": summarize(f.depths, timed, c.threads), "steal": steal,
		"throttle_before": before.Throttle, "throttle_after": after.Throttle,
		"swap_used_kb": []int64{before.SwapUsedKB, after.SwapUsedKB}, "peak_rss_kb": rss,
	}
	var checkErr error
	if c.check != "" {
		checks, ok, err := checkTimed(c.check, tags[c.model], f, timed, qrels)
		if err != nil {
			return err
		}
		sum["check"] = map[string]any{"depths": checks, "passes": ok, "tolerance": checkTolerance}
		if !ok {
			checkErr = errCheck
		}
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(sum); err != nil {
		return err
	}
	return checkErr
}

// sample is the first n of the test queries in the order of D021's halves,
// by the SHA-256 of their ID (selection.Split); all of them when n is 0.
func sample(queries map[string]string, n int) []string {
	a, b := selection.Split(slices.Collect(maps.Keys(queries)))
	ids := slices.Concat(a, b)
	if n > 0 && n < len(ids) {
		ids = ids[:n]
	}
	return ids
}

// peakRSS is the process's peak resident memory, VmHWM in
// /proc/self/status, in kB.
func peakRSS() (int64, error) {
	raw, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, err
	}
	for line := range strings.Lines(string(raw)) {
		if v, ok := strings.CutPrefix(line, "VmHWM:"); ok {
			return strconv.ParseInt(strings.TrimSuffix(strings.TrimSpace(v), " kB"), 10, 64)
		}
	}
	return 0, errors.New("/proc/self/status has no VmHWM")
}

// writeTimes writes one line per query and depth, in the sample's order:
// the query ID, k, the tokens and nanoseconds to its k-th logit, the worker
// and the nanoseconds from the pass's start to the query's.
func writeTimes(path string, depths []int, timed []timedQuery) error {
	var buf bytes.Buffer
	buf.WriteString("qid\tk\ttokens\tns\tworker\tstart_ns\n")
	for _, t := range timed {
		for j, k := range depths {
			fmt.Fprintf(&buf, "%s\t%d\t%d\t%d\t%d\t%d\n", t.qid, k, t.tokens[j], t.took[j].Nanoseconds(), t.worker, t.start.Nanoseconds())
		}
	}
	return os.WriteFile(path, buf.Bytes(), 0o644) //nolint:gosec // a result file
}

// summarize gives each depth's mean tokens and the mean, p50 and p99 of its
// times, percentiles by nearest rank (the ⌈p·n⌉-th of the n sorted times),
// and the workers over the mean time.
func summarize(depths []int, timed []timedQuery, workers int) []depthSummary {
	var out []depthSummary
	for j, k := range depths {
		ns := make([]int64, len(timed))
		var tokens, total float64
		for i, t := range timed {
			ns[i] = t.took[j].Nanoseconds()
			tokens += float64(t.tokens[j])
			total += float64(ns[i])
		}
		slices.Sort(ns)
		n := float64(len(ns))
		rank := func(p float64) float64 { return float64(ns[int(math.Ceil(p*n))-1]) / 1e9 }
		mean := total / n / 1e9
		out = append(out, depthSummary{K: k, TokensMean: tokens / n, MeanS: mean, P50S: rank(0.5), P99S: rank(0.99),
			PerS: float64(workers) / mean})
	}
	return out
}

// checkTimed compares each depth of the timed queries with the committed
// per-query file of the same reranked run, <first>.<tag>-k<k>.tsv in dir:
// every query's tokens must be equal, and the mean nDCG@10 of the timed
// queries reranked by their logits within checkTolerance of the file's mean
// over the same queries.
func checkTimed(dir, tag string, f first, timed []timedQuery, qrels eval.Qrels) ([]depthCheck, bool, error) {
	var out []depthCheck
	ok := true
	for j, k := range f.depths {
		d := depthCheck{K: k, File: fmt.Sprintf("%s.%s-k%d.tsv", f.name, tag, k), TokensEqual: true}
		raw, err := os.ReadFile(filepath.Join(dir, d.File))
		if err != nil {
			return nil, false, err
		}
		qs, err := eval.ReadStageQueries(bytes.NewReader(raw))
		if err != nil {
			return nil, false, fmt.Errorf("%s: %w", d.File, err)
		}
		before := map[string]eval.StageQuery{}
		for _, q := range qs {
			before[q.QID] = q
		}
		for _, t := range timed {
			b, found := before[t.qid]
			if !found {
				return nil, false, fmt.Errorf("%s has no query %s", d.File, t.qid)
			}
			d.TokensEqual = d.TokensEqual && b.Tokens == int64(t.tokens[j])
			cands := f.candidates(t.qid, k)
			hits := make([]eval.Hit, len(cands))
			for i, h := range cands {
				hits[i] = eval.Hit{DocID: h.DocID, Score: float64(t.logits[i])}
			}
			d.NDCG10 += eval.NDCG(qrels[t.qid], eval.Ranked(hits), 10)
			d.NDCG10Before += b.NDCG10
		}
		d.NDCG10 /= float64(len(timed))
		d.NDCG10Before /= float64(len(timed))
		ok = ok && d.TokensEqual && math.Abs(d.NDCG10-d.NDCG10Before) <= checkTolerance
		out = append(out, d)
	}
	return out, ok, nil
}
