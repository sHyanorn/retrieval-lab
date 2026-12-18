// Command rerank reranks the candidates of first-stage runs of a BEIR
// dataset's test queries with a cross-encoder (SPEC §4, Reranking; D041,
// D043).
//
// Each -first names a run file and its depths, PATH@K[,K...]. Every run's
// SHA-256 must be listed in a -sums file, and all are checked before any
// pair is scored. A query's candidates at depth k are its first k documents
// as SPEC §5 ranks the run. Each pair of a query and a document that any
// first stage holds at its greatest depth is scored once, queries in ID
// order and within a query in the order the first stages and their ranks
// give, into the score file -scores: one line per pair, holding the query
// ID, the document ID, the pair's tokens and its logit. A run that finds the
// score file continues after its last whole line; one that finds the file
// -stop exits at a whole line with status 3.
//
// Once every pair is scored it writes into -out, for each first stage and
// depth k, the reranked run <first>.<model>-k<k>.run: the candidates by
// logit, descending, ties by document ID descending, the logit printed so
// that it reads back to the same float32. With -perquery it writes into
// that directory each query's measures of each first stage, <first>.tsv,
// before scoring, and of each reranked run, with its tokens and FLOPs, and
// at the end <score file>.sha256, the SHA-256 of every first-stage run,
// the score file and every file written (SPEC §4, Reranking, item 13).
package main

import (
	"bufio"
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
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
	"sync/atomic"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/rerank"
)

// tags are the short names of rerank.Models in file names and run tags.
var tags = map[string]string{
	"cross-encoder/ms-marco-MiniLM-L6-v2":      "minilm",
	"Alibaba-NLP/gte-reranker-modernbert-base": "gte",
}

// errStopped reports a stop at the -stop file; the score file ends at a
// whole line and a later run continues it.
var errStopped = errors.New("stopped: the stop file exists; run again to continue")

type config struct {
	model, assets, ort, data      string
	firsts, sums                  []string
	scores, out, perQuery, stopAt string
	threads                       int
	every                         time.Duration // how often -stop is looked for
	timeOut, check                string        // -time's records and the per-query files it is checked against
	queries                       int           // -time's queries, 0 for all
}

// list is a flag that may be given more than once.
type list []string

func (l *list) String() string     { return strings.Join(*l, " ") }
func (l *list) Set(v string) error { *l = append(*l, v); return nil }

func main() {
	var c config
	flag.StringVar(&c.model, "model", "", "reranker: "+strings.Join(slices.Sorted(maps.Keys(rerank.Models)), " or "))
	flag.StringVar(&c.assets, "assets", "", "directory holding the rerankers' files, as rerank.Models names them")
	flag.StringVar(&c.ort, "ort", "", "path to libonnxruntime.so")
	flag.StringVar(&c.data, "data", "", "BEIR dataset directory")
	flag.Var((*list)(&c.firsts), "first", "first-stage run and its depths, PATH@K[,K...]; may be repeated")
	flag.Var((*list)(&c.sums), "sums", "file of SHA-256 sums, as sha256sum writes them, that lists the first-stage runs; may be repeated")
	flag.StringVar(&c.scores, "scores", "", "score file, continued if it exists")
	flag.StringVar(&c.out, "out", "", "directory for the reranked runs")
	flag.StringVar(&c.perQuery, "perquery", "", "directory for the per-query measures; none if empty")
	flag.StringVar(&c.stopAt, "stop", "", "stop at a whole line of the score file when this file exists")
	flag.IntVar(&c.threads, "threads", 1, "pairs scored at a time, each on one thread; with -time, queries reranked at a time")
	flag.StringVar(&c.timeOut, "time", "", "time the reranking of each query, writing its records to this file, in place of a score file and runs")
	flag.IntVar(&c.queries, "queries", 0, "with -time, the first N test queries by the SHA-256 of their ID; 0 for all")
	flag.StringVar(&c.check, "check", "", "with -time, the directory of the per-query files whose tokens and nDCG@10 the timed queries must give")
	flag.Parse()
	c.every = 10 * time.Second
	do := run
	if c.timeOut != "" {
		do = timeRun
	}
	err := do(c, os.Stdout, openModel)
	if errors.Is(err, errStopped) || errors.Is(err, errCheck) {
		fmt.Fprintln(os.Stderr, "rerank:", err)
		os.Exit(3)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "rerank:", err)
		os.Exit(1)
	}
}

// scorer builds a pair's tokens and scores them.
type scorer interface {
	Pair(query, doc string) (ids, types []int64)
	Logit(ids, types []int64) (float32, error)
}

// ortOnce loads ONNX Runtime once per process, errORT its error.
var (
	ortOnce sync.Once
	errORT  error
)

// openModel opens the reranker of c.
func openModel(c config) (scorer, error) {
	ortOnce.Do(func() { errORT = dense.Init(c.ort) })
	if errORT != nil {
		return nil, errORT
	}
	return rerank.Models[c.model].Open(c.assets)
}

// first is a first-stage run: its name, the file name without .run, its
// SHA-256, its depths, and its hits per query as SPEC §5 ranks them, as
// many as the greatest depth and the recall depths need.
type first struct {
	path, name, sha string
	depths          []int
	run             eval.Run
}

type pair struct{ q, d string }

func run(c config, stdout io.Writer, open func(config) (scorer, error)) error {
	model, ok := rerank.Models[c.model]
	if !ok {
		return fmt.Errorf("unknown -model %q", c.model)
	}
	if len(c.firsts) == 0 || c.data == "" || c.scores == "" || c.out == "" {
		return errors.New("-first, -data, -scores and -out are required")
	}
	if c.threads < 1 {
		return fmt.Errorf("-threads %d, want at least 1", c.threads)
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
	if c.perQuery != "" {
		if err := os.MkdirAll(c.perQuery, 0o755); err != nil {
			return err
		}
	}
	files := map[string]string{} // file name to SHA-256, for the manifest
	var firsts []first
	for _, arg := range c.firsts {
		f, err := parseFirst(arg)
		if err != nil {
			return err
		}
		if slices.ContainsFunc(firsts, func(g first) bool { return g.name == f.name }) {
			return fmt.Errorf("-first %s: another first stage has the name %s", arg, f.name)
		}
		if err := f.read(sums, queries); err != nil {
			return err
		}
		files[filepath.Base(f.path)] = f.sha
		if err := writeMeasures(c.perQuery, f.name, eval.StageQueries(qrels, f.run, nil), files); err != nil {
			return err
		}
		firsts = append(firsts, f)
	}
	pairs := pairsOf(firsts, queries)
	docs, err := readDocs(c.data, pairs)
	if err != nil {
		return err
	}
	text := func(p pair) (string, string) { return queries[p.q], docs[p.d] }
	s, err := open(c)
	if err != nil {
		return err
	}
	if cl, ok := s.(io.Closer); ok {
		defer cl.Close() //nolint:errcheck // the session only reads; the score file is closed apart
	}
	if err := score(c, pairs, text, s); err != nil {
		return err
	}
	scored, scoresSHA, err := readScores(c.scores, pairs)
	if err != nil {
		return err
	}
	files[filepath.Base(c.scores)] = scoresSHA
	if err := writeRuns(c, firsts, scored, model.FLOPs, qrels, files); err != nil {
		return err
	}
	if err := writeManifest(c, files); err != nil {
		return err
	}
	return json.NewEncoder(stdout).Encode(map[string]any{"pairs": len(pairs), "scores_sha256": scoresSHA})
}

// parseFirst reads PATH@K[,K...].
func parseFirst(arg string) (first, error) {
	i := strings.LastIndexByte(arg, '@')
	if i < 0 {
		return first{}, fmt.Errorf("-first %q: want PATH@K[,K...]", arg)
	}
	f := first{path: arg[:i], name: strings.TrimSuffix(filepath.Base(arg[:i]), ".run")}
	for _, s := range strings.Split(arg[i+1:], ",") {
		k, err := strconv.Atoi(s)
		if err != nil || k < 1 {
			return first{}, fmt.Errorf("-first %q: depth %q is not a positive integer", arg, s)
		}
		if !slices.Contains(f.depths, k) {
			f.depths = append(f.depths, k)
		}
	}
	slices.Sort(f.depths)
	return f, nil
}

// sum is one line of a sums file: a SHA-256 and a file's name, which may
// hold directories.
type sum struct{ hex, name, file string }

func readSums(files []string) ([]sum, error) {
	var out []sum
	for _, file := range files {
		raw, err := os.ReadFile(file)
		if err != nil {
			return nil, err
		}
		for n, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
			h, name, ok := strings.Cut(line, "  ")
			if !ok || len(h) != 64 {
				return nil, fmt.Errorf("%s line %d: want \"SHA-256  NAME\"", file, n+1)
			}
			out = append(out, sum{h, strings.TrimPrefix(name, "*"), file})
		}
	}
	return out, nil
}

// checkSum requires raw, the file at path, to have the SHA-256 of the one
// entry of sums whose name ends the path, and returns it.
func checkSum(path string, raw []byte, sums []sum) (string, error) {
	slashed := "/" + filepath.ToSlash(filepath.Clean(path))
	var want []sum
	for _, s := range sums {
		if strings.HasSuffix(slashed, "/"+s.name) {
			want = append(want, s)
		}
	}
	if len(want) != 1 {
		return "", fmt.Errorf("first stage %s: %d entries of the sums files name it, want 1", path, len(want))
	}
	got := digest(raw)
	if got != want[0].hex {
		return "", fmt.Errorf("first stage %s: SHA-256 %s, want %s (%s)", path, got, want[0].hex, want[0].file)
	}
	return got, nil
}

// read reads the run once, checks its SHA-256 against sums, ranks each
// query's hits as SPEC §5 does and refuses a query that is not a test query.
func (f *first) read(sums []sum, queries map[string]string) error {
	raw, err := os.ReadFile(f.path)
	if err != nil {
		return err
	}
	if f.sha, err = checkSum(f.path, raw, sums); err != nil {
		return err
	}
	r, err := eval.ReadRun(bytes.NewReader(raw))
	if err != nil {
		return fmt.Errorf("%s: %w", f.path, err)
	}
	keep := max(f.depths[len(f.depths)-1], eval.RecallDepths[len(eval.RecallDepths)-1])
	for qid, hits := range r {
		if _, ok := queries[qid]; !ok {
			return fmt.Errorf("%s: query %s is not a test query", f.path, qid)
		}
		h := eval.Ranked(hits)
		r[qid] = h[:min(len(h), keep)]
	}
	f.run = r
	return nil
}

// candidates are query qid's first k documents.
func (f first) candidates(qid string, k int) []eval.Hit {
	h := f.run[qid]
	return h[:min(k, len(h))]
}

// pairsOf lists the pairs to score: for each query in ID order, the
// candidates of each first stage at its greatest depth, each document once.
func pairsOf(firsts []first, queries map[string]string) []pair {
	var pairs []pair
	for _, qid := range slices.Sorted(maps.Keys(queries)) {
		seen := map[string]bool{}
		for _, f := range firsts {
			for _, h := range f.candidates(qid, f.depths[len(f.depths)-1]) {
				if !seen[h.DocID] {
					seen[h.DocID] = true
					pairs = append(pairs, pair{qid, h.DocID})
				}
			}
		}
	}
	return pairs
}

// readDocs reads the reranker's text of every document of pairs from the
// corpus, keeping no other.
func readDocs(dir string, pairs []pair) (map[string]string, error) {
	docs := map[string]string{}
	for _, p := range pairs {
		docs[p.d] = ""
	}
	found := map[string]bool{}
	err := beir.Corpus(dir, func(d beir.Doc) error {
		if _, ok := docs[d.ID]; ok {
			if found[d.ID] {
				return fmt.Errorf("document %s is twice in the corpus", d.ID)
			}
			docs[d.ID] = rerank.DocText(d)
			found[d.ID] = true
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(found) != len(docs) {
		return nil, fmt.Errorf("%d of the %d candidate documents are not in the corpus", len(docs)-len(found), len(docs))
	}
	return docs, nil
}

// result is one pair's score.
type result struct {
	i, tokens int
	logit     float32
	err       error
}

// score scores the pairs the score file does not hold yet, c.threads at a
// time, and appends them in order, each line written as soon as every
// earlier pair's is.
func score(c config, pairs []pair, text func(pair) (string, string), s scorer) error {
	f, held, err := openScores(c.scores, pairs)
	if err != nil {
		return err
	}
	defer f.Close() //nolint:errcheck // every line is flushed and the Sync's error reported
	// A score file of another model holds other token counts.
	done := len(held)
	for _, i := range []int{0, done - 1} {
		if done == 0 {
			break
		}
		if ids, _ := s.Pair(text(pairs[i])); len(ids) != held[i].tokens {
			return fmt.Errorf("%s line %d: %d tokens, this model makes %d; the file belongs to another model", c.scores, i+1, held[i].tokens, len(ids))
		}
	}
	stop := make(chan struct{})
	var stopOnce sync.Once
	halt := func() { stopOnce.Do(func() { close(stop) }) }
	var stopped atomic.Bool
	jobs, results := make(chan int), make(chan result)
	go func() {
		defer close(jobs)
		var last time.Time
		for i := done; i < len(pairs); i++ {
			if c.stopAt != "" && time.Since(last) >= c.every {
				last = time.Now()
				if _, err := os.Stat(c.stopAt); err == nil {
					stopped.Store(true)
					return
				}
			}
			select {
			case jobs <- i:
			case <-stop:
				return
			}
		}
	}()
	var wg sync.WaitGroup
	for range c.threads {
		wg.Go(func() {
			for i := range jobs {
				ids, types := s.Pair(text(pairs[i]))
				v, err := s.Logit(ids, types)
				if err == nil && (math.IsNaN(float64(v)) || math.IsInf(float64(v), 0)) {
					err = fmt.Errorf("query %s, document %s: logit %v", pairs[i].q, pairs[i].d, v)
				}
				results <- result{i, len(ids), v, err}
			}
		})
	}
	go func() { wg.Wait(); close(results) }()

	w := bufio.NewWriter(f)
	pending := map[int]result{}
	var scoreErr, writeErr error
	for r := range results {
		if r.err != nil {
			scoreErr = cmp.Or(scoreErr, r.err)
			halt()
			continue
		}
		pending[r.i] = r
		for p, ok := pending[done]; ok && writeErr == nil; p, ok = pending[done] {
			_, writeErr = fmt.Fprintf(w, "%s\t%s\t%d\t%s\n", pairs[done].q, pairs[done].d, p.tokens, strconv.FormatFloat(float64(p.logit), 'g', -1, 32))
			delete(pending, done)
			done++
		}
		if writeErr == nil {
			writeErr = w.Flush()
		}
		if writeErr != nil {
			halt()
		}
	}
	if err := cmp.Or(scoreErr, writeErr, f.Sync()); err != nil {
		return err
	}
	if stopped.Load() {
		return errStopped
	}
	return nil
}

// openScores opens the score file for appending after its last whole line,
// cutting any part of a line after it, and returns how many pairs it
// holds. Its lines must be those of the first pairs, in order.
func openScores(path string, pairs []pair) (*os.File, []scored, error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o644) //nolint:gosec // a result file
	if err != nil {
		return nil, nil, err
	}
	raw, err := io.ReadAll(f)
	if err != nil {
		f.Close() //nolint:errcheck // the read error is the one to report
		return nil, nil, err
	}
	whole := bytes.LastIndexByte(raw, '\n') + 1
	var held []scored
	for line := range strings.Lines(string(raw[:whole])) {
		v, err := parseScore(line, pairs, len(held))
		if err != nil {
			f.Close() //nolint:errcheck // the parse error is the one to report
			return nil, nil, fmt.Errorf("%s line %d: %w", path, len(held)+1, err)
		}
		held = append(held, v)
	}
	if err := f.Truncate(int64(whole)); err != nil {
		f.Close() //nolint:errcheck // the truncate error is the one to report
		return nil, nil, err
	}
	if _, err := f.Seek(int64(whole), io.SeekStart); err != nil {
		f.Close() //nolint:errcheck // the seek error is the one to report
		return nil, nil, err
	}
	return f, held, nil
}

// scored is a pair's tokens and logit.
type scored struct {
	tokens int
	logit  float32
}

// parseScore reads line i of a score file, which must be the line of
// pairs[i].
func parseScore(line string, pairs []pair, i int) (scored, error) {
	f := strings.Split(strings.TrimSuffix(line, "\n"), "\t")
	if len(f) != 4 {
		return scored{}, fmt.Errorf("%d fields, want 4", len(f))
	}
	if i >= len(pairs) || f[0] != pairs[i].q || f[1] != pairs[i].d {
		return scored{}, fmt.Errorf("pair %s %s, not the pair of this place; the file belongs to other first stages", f[0], f[1])
	}
	n, err := strconv.Atoi(f[2])
	if err != nil || n < 1 {
		return scored{}, fmt.Errorf("tokens %q", f[2])
	}
	v, err := strconv.ParseFloat(f[3], 32)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return scored{}, fmt.Errorf("logit %q", f[3])
	}
	return scored{n, float32(v)}, nil
}

// readScores reads the finished score file, which must hold every pair, and
// returns its scores and SHA-256.
func readScores(path string, pairs []pair) (map[pair]scored, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	out := make(map[pair]scored, len(pairs))
	i := 0
	for line := range strings.Lines(string(raw)) {
		s, err := parseScore(line, pairs, i)
		if err != nil {
			return nil, "", fmt.Errorf("%s line %d: %w", path, i+1, err)
		}
		out[pairs[i]] = s
		i++
	}
	if i != len(pairs) {
		return nil, "", fmt.Errorf("%s holds %d pairs, want %d", path, i, len(pairs))
	}
	return out, digest(raw), nil
}

// reorder orders a query's candidates by logit, descending, ties by
// document ID descending (SPEC §4, Reranking, item 6); tiesAscending breaks
// the rule for the test that must catch it.
func reorder(hits []eval.Hit, tiesAscending bool) {
	slices.SortStableFunc(hits, func(a, b eval.Hit) int {
		if c := cmp.Compare(b.Score, a.Score); c != 0 || tiesAscending {
			return cmp.Or(c, strings.Compare(a.DocID, b.DocID))
		}
		return strings.Compare(b.DocID, a.DocID)
	})
}

// writeRuns writes each first stage's reranked run at each depth and, with
// -perquery, the per-query measures.
func writeRuns(c config, firsts []first, scores map[pair]scored, flops func(int) int64, qrels eval.Qrels, files map[string]string) error {
	if err := os.MkdirAll(c.out, 0o755); err != nil {
		return err
	}
	for _, f := range firsts {
		for _, k := range f.depths {
			name := fmt.Sprintf("%s.%s-k%d", f.name, tags[c.model], k)
			cost := map[string][2]int64{}
			var buf bytes.Buffer
			for _, qid := range slices.Sorted(maps.Keys(f.run)) {
				cands := f.candidates(qid, k)
				hits := make([]eval.Hit, len(cands))
				var tokens, ops int64 // and FLOPs
				for i, h := range cands {
					s, ok := scores[pair{qid, h.DocID}]
					if !ok {
						return fmt.Errorf("query %s, document %s: no score", qid, h.DocID)
					}
					hits[i] = eval.Hit{DocID: h.DocID, Score: float64(s.logit)}
					tokens += int64(s.tokens)
					ops += flops(s.tokens)
				}
				cost[qid] = [2]int64{tokens, ops}
				reorder(hits, false)
				for i, h := range hits {
					fmt.Fprintf(&buf, "%s Q0 %s %d %s %s-k%d\n", qid, h.DocID, i+1, strconv.FormatFloat(h.Score, 'g', -1, 32), tags[c.model], k)
				}
			}
			path := filepath.Join(c.out, name+".run")
			if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil { //nolint:gosec // a run file
				return err
			}
			files[name+".run"] = digest(buf.Bytes())
			// The measures are those of the file as trec_eval reads it.
			r, err := eval.ReadRun(&buf)
			if err != nil {
				return fmt.Errorf("%s: %w", path, err)
			}
			qs := eval.StageQueries(qrels, r, func(qid string) (int64, int64) { return cost[qid][0], cost[qid][1] })
			if err := writeMeasures(c.perQuery, name, qs, files); err != nil {
				return err
			}
		}
	}
	return nil
}

// writeMeasures writes dir/name.tsv and records its SHA-256 in files;
// nothing without a directory.
func writeMeasures(dir, name string, qs []eval.StageQuery, files map[string]string) error {
	if dir == "" {
		return nil
	}
	var buf bytes.Buffer
	if err := eval.WriteStageQueries(&buf, qs); err != nil {
		return err
	}
	files[name+".tsv"] = digest(buf.Bytes())
	return os.WriteFile(filepath.Join(dir, name+".tsv"), buf.Bytes(), 0o644) //nolint:gosec // a result file
}

// writeManifest writes into -perquery, as <score file>.sha256 in
// sha256sum's format, the SHA-256 of every file in files.
func writeManifest(c config, files map[string]string) error {
	if c.perQuery == "" {
		return nil
	}
	var buf bytes.Buffer
	for _, name := range slices.Sorted(maps.Keys(files)) {
		fmt.Fprintf(&buf, "%s  %s\n", files[name], name)
	}
	return os.WriteFile(filepath.Join(c.perQuery, filepath.Base(c.scores)+".sha256"), buf.Bytes(), 0o644) //nolint:gosec // a result file
}

func digest(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}
