package main

import (
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

var recallResults = filepath.Join("..", "..", "results", "gate-recall")

// recallDepths are the depths at which Recall is measured: two of a prompt and
// one of a first stage.
var recallDepths = [3]int{10, 20, 100}

// writeRecall writes a file of results/gate-recall.
func writeRecall(t *testing.T, name, text string) {
	t.Helper()
	if err := os.MkdirAll(recallResults, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(recallResults, name), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

// recallTable reads the lines of a file of results/gate-recall and the places of
// its columns.
func recallTable(t *testing.T, name string) ([][]string, map[string]int) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(recallResults, name))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")
	at := map[string]int{}
	for i, name := range strings.Split(lines[0], "\t") {
		at[name] = i
	}
	var out [][]string
	for _, line := range lines[1:] {
		out = append(out, strings.Split(line, "\t"))
	}
	return out, at
}

// TestRecallQueries writes results/gate-recall/SET-queries.tsv: for each query the
// number of its relevant documents and, for each system, how many of them are in
// its top 10, 20 and 100, or "-" where it found nothing. The systems are the runs in
// a directory named SET, with the qrels as qrels.txt: those that
// scripts/gate-unjudged.py or scripts/gate-products.py write, or for quora and
// dbpedia-entity the bm25.run of "bin/bm25 -k 100" beside the qrels/test.tsv of
// scripts/data.sh. A directory without runs is a dataset as scripts/data.sh unpacks
// it, whose systems are those of results/rerank/perquery:
//
//	RL_RECALL_QUERIES=../retrieval-lab-data/unjudged/fiqa go test -run TestRecallQueries -v ./cmd/gate
func TestRecallQueries(t *testing.T) {
	dir := os.Getenv("RL_RECALL_QUERIES")
	if dir == "" {
		t.Skip("set RL_RECALL_QUERIES to a directory of runs to count what each finds")
	}
	set := filepath.Base(dir)
	rows, systems := map[string][]string{}, []string{}
	var qrels eval.Qrels
	if runs, err := filepath.Glob(filepath.Join(dir, "*.run")); err != nil || len(runs) > 0 {
		c := readCollection(t, dir)
		qrels, systems = c.full, c.systems
		for _, s := range systems {
			for i, qid := range c.qids {
				cell := "-"
				if hits := c.runs[s][i]; len(hits) > 0 {
					var n [3]int
					for place, h := range hits {
						for j, k := range recallDepths {
							if place < k && qrels[qid][h.DocID] > 0 {
								n[j]++
							}
						}
					}
					cell = fmt.Sprintf("%d/%d/%d", n[0], n[1], n[2])
				}
				rows[qid] = append(rows[qid], cell)
			}
		}
	} else {
		if qrels, err = read(filepath.Join(dir, "qrels", "test.tsv"), eval.ReadQrels); err != nil {
			t.Fatal(err)
		}
		stage := func(name string) []eval.StageQuery {
			f, err := os.Open(filepath.Join("..", "..", "results", "rerank", "perquery", set+"."+name+".tsv"))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close() //nolint:errcheck // read-only
			qs, err := eval.ReadStageQueries(f)
			if err != nil || len(qs) != len(qrels) {
				t.Fatalf("%s: %d queries, want %d; %v", name, len(qs), len(qrels), err)
			}
			return qs
		}
		for _, first := range []string{"hybrid", "multifield"} {
			// Where the first stage found nothing the reranker read no token.
			empty := map[string]bool{}
			for _, q := range stage(first + ".minilm-k100") {
				empty[q.QID] = q.Tokens == 0
			}
			paths, err := filepath.Glob(filepath.Join("..", "..", "results", "rerank", "perquery", set+"."+first+"*.tsv"))
			if err != nil {
				t.Fatal(err)
			}
			for _, path := range paths {
				name := strings.TrimSuffix(strings.TrimPrefix(filepath.Base(path), set+"."), ".tsv")
				systems = append(systems, name)
				for _, q := range stage(name) {
					cell := "-"
					if !empty[q.QID] {
						found := func(depth int) int {
							return int(math.Round(q.Recall[depth] * float64(relevantDocuments(qrels[q.QID]))))
						}
						cell = fmt.Sprintf("%d/%d/%d", found(0), found(1), found(3)) // eval.RecallDepths
					}
					rows[q.QID] = append(rows[q.QID], cell)
				}
			}
		}
	}
	out := "qid\trelevant\t" + strings.Join(systems, "\t") + "\n"
	for _, qid := range slices.Sorted(maps.Keys(qrels)) {
		out += fmt.Sprintf("%s\t%d\t%s\n", qid, relevantDocuments(qrels[qid]), strings.Join(rows[qid], "\t"))
	}
	writeRecall(t, set+"-queries.tsv", out)
}

func relevantDocuments(judged map[string]int) int {
	n := 0
	for _, g := range judged {
		if g > 0 {
			n++
		}
	}
	return n
}

// strata are the queries by the number of their relevant documents.
var strata = []struct {
	name        string
	least, most int
}{{"one", 1, 1}, {"two to five", 2, 5}, {"more than five", 6, math.MaxInt}}

// recallOptions are the gate's with -metric recall@k.
func recallOptions(t *testing.T, k int) options {
	t.Helper()
	opt := defaults()
	if err := opt.setMetric(fmt.Sprintf("recall@%d", k)); err != nil {
		t.Fatal(err)
	}
	return opt
}

// passesKept reports whether the command passes a candidate in which each query
// whose Recall does not change keeps its documents: by rep, which judgeScores makes
// of the scores alone, or since the two runs then hold the same documents (D105).
func passesKept(rep report, base, cand []float64) bool {
	return rep.Verdict == pass || slices.Equal(base, cand) && !tooFew(rep.Queries, level)
}

// The command gives a draw the verdict that the counts of D110 and D113 give it,
// where the queries keep their documents and where each gets another one.
func TestCountsAreTheCommands(t *testing.T) {
	r := rand.New(rand.NewPCG(110, 1))
	opt := recallOptions(t, 5)
	same := 0
	for range 40 {
		for _, n := range []int{30, 80} {
			before, after := map[int]int{}, map[int]int{}
			base, cand := make([]float64, n), make([]float64, n)
			for i := range n {
				if r.Float64() < 0.8 {
					before[i+1], base[i] = 2, 1
					if r.Float64() >= 0.05 {
						after[i+1], cand[i] = 2, 1
					}
				}
			}
			q, one := answers(n, 5, before)
			_, other := answers(n, 5, after)
			rep := judgeScores(base, cand, nil, opt)
			if slices.Equal(base, cand) {
				same++
			}
			for name, c := range map[string]struct {
				cand string
				pass bool
			}{"kept": {other, passesKept(rep, base, cand)}, "others": {strings.ReplaceAll(other, " 5 995 t", "o 5 995 t"), rep.Verdict == pass}} {
				if code, _, summary := gateRun(t, files(t, map[string]string{"qrels": q, "baseline": one, "candidate": c.cand}), "-metric", "recall@5"); (code == 0) != c.pass {
					t.Fatalf("%s, %d queries: exit %d, counted as a pass: %v\n%s", name, n, code, c.pass, summary)
				}
			}
		}
	}
	if same < 5 {
		t.Fatalf("%d draws without a change are too few to tell", same)
	}
}

// TestRecallRates measures how often each verdict comes with -metric, as D110
// registers it, from the files of TestRecallQueries, and writes
// results/gate-recall/SET.tsv. A line has a stratum of the queries, a depth, a
// kind of candidate, the baseline and the system that the candidate comes from,
// the baseline's Recall, the number of queries in a draw, the draws, those that
// pass and those that fail, and the same by nDCG's rule on the same numbers. In
// these every query gets some other document. The last column has the draws that pass
// where each query whose Recall does not change keeps its documents. The kinds, each
// of which changes the mean by 5% of the baseline's or not at all:
//
//   - worse: each query takes the results of a system whose Recall is at least 5%
//     lower with the probability that makes the loss 5%, and else the baseline's
//   - better: the same with a system whose Recall is at least 5% higher
//   - equal: the two systems change places for a query with probability 1/2
//   - few: the same for a part of the queries alone, so that the Recall of 4% of
//     them changes, half of them up, and else the baseline's results
//   - lost: a query loses all its relevant documents with probability 5%
//   - holes: each relevant document is gone with probability 5%, as from an index
//     that lacks a part of the corpus
//
// With one relevant document a query, lost and holes are the same:
//
//	RL_RECALL_RATES=fiqa go test -run TestRecallRates -v ./cmd/gate
func TestRecallRates(t *testing.T) {
	set := os.Getenv("RL_RECALL_RATES")
	if set == "" {
		t.Skip("set RL_RECALL_RATES to a set of results/gate-recall to measure the rates of D110")
	}
	const draws, change, few = 1000, 0.05, 0.04
	rows, at := recallTable(t, set+"-queries.tsv")
	systems := slices.DeleteFunc(slices.Sorted(maps.Keys(at)), func(s string) bool { return s == "qid" || s == "relevant" })
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for _, stratum := range strata {
		var relevant []float64
		found := map[string][][3]float64{}
		for _, f := range rows {
			n, err := strconv.Atoi(f[at["relevant"]])
			if err != nil {
				t.Fatal(err)
			}
			if n < stratum.least || n > stratum.most {
				continue
			}
			relevant = append(relevant, float64(n))
			for _, s := range systems {
				var v [3]float64
				if f[at[s]] != "-" {
					if _, err := fmt.Sscanf(f[at[s]], "%g/%g/%g", &v[0], &v[1], &v[2]); err != nil {
						t.Fatal(err)
					}
				}
				found[s] = append(found[s], v)
			}
		}
		if len(relevant) < 100 {
			continue
		}
		for depth, k := range recallDepths {
			opt := recallOptions(t, k)
			recall := func(s string, q int) float64 { return found[s][q][depth] / relevant[q] }
			mean := map[string]float64{}
			for _, s := range systems {
				for q := range relevant {
					mean[s] += recall(s, q) / float64(len(relevant))
				}
			}
			measure := func(kind, x, y string, query func(r *rand.Rand, q int) (base, cand float64)) {
				for _, n := range []int{30, 50, 100, 300, 1000} {
					key := fmt.Sprintf("%s\t%s\t%d\t%s\t%s\t%s\t%.4f\t%d\t%d", set, stratum.name, k, kind, x, y, mean[x], n, draws)
					cells.run(key, func(r *rand.Rand) []int {
						counts := make([]int, 5)
						base, cand := make([]float64, n), make([]float64, n)
						for range draws {
							for i := range base {
								base[i], cand[i] = query(r, r.IntN(len(relevant)))
							}
							for i, opt := range []options{opt, defaults()} {
								rep := judgeScores(base, cand, nil, opt)
								switch rep.Verdict {
								case pass:
									counts[2*i]++
								case fail:
									counts[2*i+1]++
								}
								if opt.metric != "" && passesKept(rep, base, cand) {
									counts[4]++
								}
							}
						}
						return counts
					})
				}
			}
			for _, x := range systems {
				for _, y := range systems {
					if gain := mean[y]/mean[x] - 1; x != y && math.Abs(gain) >= change {
						measure(map[bool]string{true: "better", false: "worse"}[gain > 0], x, y, func(r *rand.Rand, q int) (float64, float64) {
							if r.Float64() < change/math.Abs(gain) {
								return recall(x, q), recall(y, q)
							}
							return recall(x, q), recall(x, q)
						})
					}
					if x < y {
						measure("equal", x, y, func(r *rand.Rand, q int) (float64, float64) {
							if r.IntN(2) == 0 {
								return recall(x, q), recall(y, q)
							}
							return recall(y, q), recall(x, q)
						})
						differ := 0.0
						for q := range relevant {
							if recall(x, q) != recall(y, q) {
								differ += 1 / float64(len(relevant))
							}
						}
						if differ < few {
							continue
						}
						measure("few", x, y, func(r *rand.Rand, q int) (float64, float64) {
							switch u := r.Float64() * differ / few; {
							case u < 0.5:
								return recall(x, q), recall(y, q)
							case u < 1:
								return recall(y, q), recall(x, q)
							}
							return recall(x, q), recall(x, q)
						})
					}
				}
				measure("lost", x, "-", func(r *rand.Rand, q int) (float64, float64) {
					if r.Float64() < change {
						return recall(x, q), 0
					}
					return recall(x, q), recall(x, q)
				})
				if stratum.most == 1 {
					continue
				}
				measure("holes", x, "-", func(r *rand.Rand, q int) (float64, float64) {
					left := 0
					for range int(found[x][q][depth]) {
						if r.Float64() >= change {
							left++
						}
					}
					return recall(x, q), float64(left) / relevant[q]
				})
			}
		}
	}
	cells.wg.Wait()
	out := "dataset\tstratum\tk\tkind\tbaseline\tcandidate\tmean\tqueries\tdraws\tpassed\tfailed\tndcg_passed\tndcg_failed\tkept_passed\n"
	for _, line := range cells.lines {
		out += *line + "\n"
	}
	writeRecall(t, set+".tsv", out)
}

// TestRecallUnjudged counts by the criteria of D100 what its rule does with
// -metric (D109), on the runs of D100: the draws of 100 and 300 queries that fail
// for each ordered pair of two systems, for the exchange of the two and for random
// documents in place of every result, and how many of these failures the rule
// turns into "cannot tell". The qrels are those of the dataset, "given", or judge
// the baseline's top k alone, "top". It writes
// results/gate-recall/unjudged-SET.tsv:
//
//	RL_RECALL_UNJUDGED=../retrieval-lab-data/unjudged/fiqa go test -run TestRecallUnjudged -v ./cmd/gate
func TestRecallUnjudged(t *testing.T) {
	dir := os.Getenv("RL_RECALL_UNJUDGED")
	if dir == "" {
		t.Skip("set RL_RECALL_UNJUDGED to a directory of runs to measure the rates of D109")
	}
	c := readCollection(t, dir)
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	random := rand.New(rand.NewPCG(109, 1))
	for _, k := range []int{10, 20} {
		opt := recallOptions(t, k)
		full := opt.gains(c.full)
		top := func(hits []eval.Hit) []eval.Hit { return hits[:min(k, len(hits))] }
		measure := func(x, y, side string, one, other [][]eval.Hit) {
			var pairs []pair
			for i, qid := range c.qids {
				pairs = append(pairs, pair{qid, opt.score(full[qid], one[i]), opt.score(full[qid], other[i])})
			}
			sum := summarize(pairs, lostAll, level)
			if side == "" {
				side = sideOf(sum)
			}
			for _, judged := range []string{"top", "given"} {
				for _, n := range []int{100, 300} {
					key := fmt.Sprintf("%s\t%s\t%s\t%s\t%.4f\t%+.4f\t%s\t%d\t%d\t%d", c.name, x, y, side, sum.Baseline, sum.Change, judged, k, n, cellDraws)
					cells.run(key, func(r *rand.Rand) []int {
						counts := make([]int, 2)
						for range cellDraws {
							gains, base, cand := eval.Qrels{}, eval.Run{}, eval.Run{}
							qids, pairs, unjudged := drawIDs[:n], make([]pair, n), 0.0
							for i, id := range qids {
								q := r.IntN(len(c.qids))
								b, d := one[q], other[q]
								if side == "equal" && r.IntN(2) == 0 {
									b, d = d, b
								}
								gains[id], base[id], cand[id] = full[c.qids[q]], top(b), top(d)
								if judged == "top" {
									gains[id] = map[string]int{}
									for _, h := range base[id] {
										gains[id][h.DocID] = full[c.qids[q]][h.DocID]
									}
								}
								if len(base[id]) == 0 {
									unjudged++
								} else {
									unjudged += unjudgedShare(gains[id], base[id])
								}
								pairs[i] = pair{id, opt.score(gains[id], base[id]), opt.score(gains[id], cand[id])}
							}
							if compare(pairs, nil, nil, nil, nil, opt).Verdict != fail {
								continue
							}
							counts[0]++
							if unjudged/float64(n) > mostUnjudged {
								continue
							}
							supposed := supposing(gains, base, toJudge(qids, gains, base, cand, []eval.Run{base, cand}, nil, k), k)
							for i, id := range qids {
								if len(cand[id]) > 0 {
									pairs[i].Baseline, pairs[i].Candidate = opt.score(supposed[id], base[id]), opt.score(supposed[id], cand[id])
								}
							}
							if compare(pairs, nil, nil, nil, nil, opt).Verdict != fail {
								counts[1]++
							}
						}
						return counts
					})
				}
			}
		}
		for _, x := range c.systems {
			for _, y := range c.systems {
				if x != y {
					measure(x, y, "", c.runs[x], c.runs[y])
				}
				if x < y {
					measure(x, y, "equal", c.runs[x], c.runs[y])
				}
			}
			measure(x, "random", "broken", c.runs[x], c.broken(random, c.runs[x], 1))
		}
	}
	cells.wg.Wait()
	out := "dataset\tbaseline\tcandidate\ttruth\tmean\tchange\tjudged\tk\tqueries\tdraws\tfailed\tturned\n"
	for _, line := range cells.lines {
		out += *line + "\n"
	}
	writeRecall(t, "unjudged-"+c.name+".tsv", out)
}

// chunked is what scripts/gate-chunks.py writes for one way to cut the articles:
// the relevant chunks and the three runs, whose IDs are the article and the
// chunk's number, and what a chunk is called by its number, its text and its place.
type chunked struct {
	qrels eval.Qrels
	runs  map[string]eval.Run
	names map[string]map[string]string
}

// chunkIDs are the ways to name a chunk, by the columns of ids.tsv.
var chunkIDs = []string{"number", "text", "place"}

func readChunked(t *testing.T, dir string) chunked {
	t.Helper()
	c := chunked{runs: map[string]eval.Run{}, names: map[string]map[string]string{}}
	var err error
	if c.qrels, err = read(filepath.Join(dir, "qrels.txt"), eval.ReadQrels); err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"bm25", "dense", "hybrid"} {
		run, err := read(filepath.Join(dir, s+".run"), eval.ReadRun)
		if err != nil {
			t.Fatal(err)
		}
		for qid, hits := range run {
			run[qid] = eval.Ranked(hits)
		}
		c.runs[s] = run
	}
	b, err := os.ReadFile(filepath.Join(dir, "ids.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	for line := range strings.Lines(string(b)) {
		f := strings.Split(strings.TrimSpace(line), "\t")
		for i, kind := range chunkIDs {
			if c.names[kind] == nil {
				c.names[kind] = map[string]string{}
			}
			c.names[kind][f[0]] = f[i]
		}
	}
	return c
}

// TestRecallIDs counts how often the gate says that the document IDs may have
// changed (D108), over all pairs of two systems, and writes
// results/gate-recall/ids-SET.tsv. In a directory of scripts/gate-unjudged.py or
// scripts/gate-products.py no ID changed. In one of scripts/gate-chunks.py a line
// has the way in which the documents were cut for the baseline and for the
// candidate, the way in which the chunks are named, and whose chunks the qrels
// judge:
//
//	RL_RECALL_IDS=../retrieval-lab-data/squad-train go test -run TestRecallIDs -v ./cmd/gate
func TestRecallIDs(t *testing.T) {
	dir := os.Getenv("RL_RECALL_IDS")
	if dir == "" {
		t.Skip("set RL_RECALL_IDS to a directory of runs to measure the rates of D108")
	}
	const draws = 50 // for each pair of systems
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	// measure adds the lines of the pairs of the runs of one and other, whose
	// documents have the names that name gives.
	measure := func(key string, qrels eval.Qrels, one, other map[string]eval.Run, same bool, name func(run int, doc string) string) {
		qids := slices.Sorted(maps.Keys(qrels))
		for _, k := range []int{10, 20} {
			opt := recallOptions(t, k)
			gains := opt.gains(qrels)
			for _, n := range []int{30, 100, 300} {
				cells.run(fmt.Sprintf("%s\t%d\t%d", key, k, n), func(r *rand.Rand) []int {
					tries, said := 0, 0
					for _, x := range slices.Sorted(maps.Keys(one)) {
						for _, y := range slices.Sorted(maps.Keys(other)) {
							if same && x == y {
								continue
							}
							for range draws {
								tops, s := [2]eval.Run{{}, {}}, summary{}
								for _, i := range r.Perm(len(qids))[:n] {
									qid := qids[i]
									for j, run := range []eval.Run{one[x], other[y]} {
										hits := run[qid]
										for _, h := range hits[:min(k, len(hits))] {
											tops[j][qid] = append(tops[j][qid], eval.Hit{DocID: name(j, h.DocID)})
										}
									}
									s.Baseline += opt.score(gains[qid], tops[0][qid]) / float64(n)
									s.Candidate += opt.score(gains[qid], tops[1][qid]) / float64(n)
								}
								if tries++; otherIDs(s, tops[0], tops[1], k) != "" {
									said++
								}
							}
						}
					}
					return []int{tries, said}
				})
			}
		}
	}
	set := filepath.Base(dir)
	if _, err := os.Stat(filepath.Join(dir, "questions.tsv")); err != nil {
		c := readCollection(t, dir)
		runs := map[string]eval.Run{}
		for _, s := range c.systems {
			runs[s] = eval.Run{}
			for i, qid := range c.qids {
				runs[s][qid] = c.runs[s][i]
			}
		}
		measure(set+"\t-\t-\t-\t-", c.full, runs, runs, true, func(_ int, doc string) string { return doc })
	} else {
		cuts := []string{"400-0", "400-100", "800-0"}
		all := map[string]chunked{}
		for _, cut := range cuts {
			all[cut] = readChunked(t, filepath.Join(dir, cut))
		}
		for _, a := range cuts {
			for _, b := range cuts {
				for _, kind := range chunkIDs {
					names := [2]map[string]string{all[a].names[kind], all[b].names[kind]}
					for of, whose := range []string{"baseline", "candidate"} {
						if a == b && of == 1 {
							continue // the same qrels
						}
						qrels := eval.Qrels{}
						for qid, judged := range all[[]string{a, b}[of]].qrels {
							qrels[qid] = map[string]int{}
							for doc, g := range judged {
								qrels[qid][names[of][doc]] = g
							}
						}
						measure(strings.Join([]string{set, a, b, kind, whose}, "\t"), qrels, all[a].runs, all[b].runs, a == b, func(run int, doc string) string { return names[run][doc] })
					}
				}
			}
		}
	}
	cells.wg.Wait()
	out := "set\tbaseline_chunks\tcandidate_chunks\tids\tqrels_of\tk\tqueries\tdraws\tsaid\n"
	for _, line := range cells.lines {
		out += *line + "\n"
	}
	writeRecall(t, "ids-"+set+".tsv", out)
}

// recallCount is the sum of some lines of results/gate-recall: draws, those that
// pass and fail, the same by nDCG's rule, the lines, and the highest share of one
// line that passes.
type recallCount struct {
	n     [6]float64 // draws, passed, failed, both by nDCG's rule, and passed where the queries keep their documents
	lines int
	most  float64
}

// passes, open and fails are the shares of the three verdicts, by nDCG's rule for 1.
func (c recallCount) passes(rule int) string { return share(c.n[1+2*rule], c.n[0]) }
func (c recallCount) fails(rule int) string  { return share(c.n[2+2*rule], c.n[0]) }
func (c recallCount) open(rule int) string {
	return share(c.n[0]-c.n[1+2*rule]-c.n[2+2*rule], c.n[0])
}

// share is n of all in percent, with one decimal below 10.
func share(n, of float64) string {
	if p := 100 * n / of; p < 9.95 {
		return fmt.Sprintf("%.1f%%", p)
	}
	return fmt.Sprintf("%.0f%%", 100*n/of)
}

// recallRates adds up the lines of TestRecallRates for the sets that keep takes.
func recallRates(t *testing.T, sets []string, keep func(stratum, k, kind, queries string) bool) recallCount {
	t.Helper()
	var c recallCount
	for _, set := range sets {
		rows, at := recallTable(t, set+".tsv")
		for _, f := range rows {
			if !keep(f[at["stratum"]], f[at["k"]], f[at["kind"]], f[at["queries"]]) {
				continue
			}
			var v [6]float64
			for i := range v {
				var err error
				if v[i], err = strconv.ParseFloat(f[at["draws"]+i], 64); err != nil {
					t.Fatal(err)
				}
				c.n[i] += v[i]
			}
			c.lines, c.most = c.lines+1, max(c.most, v[1]/v[0])
		}
	}
	return c
}

// recallHits returns how much the share of the queries with a relevant document in
// the top k changes from the baseline to the candidate of a line of TestRecallRates,
// by all queries of its group, from the set's file of TestRecallQueries.
func recallHits(t *testing.T, set string) func(stratum, k, base, cand string) float64 {
	t.Helper()
	rows, at := recallTable(t, set+"-queries.tsv")
	hits, all := map[string]float64{}, map[string]float64{}
	for _, f := range rows {
		n, err := strconv.Atoi(f[at["relevant"]])
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range strata {
			if n < s.least || n > s.most {
				continue
			}
			all[s.name]++
			for system, i := range at {
				for j, found := range strings.Split(f[i], "/") {
					if system != "qid" && system != "relevant" && found != "0" && found != "-" {
						hits[strings.Join([]string{s.name, fmt.Sprint(recallDepths[j]), system}, "\t")]++
					}
				}
			}
		}
	}
	return func(stratum, k, base, cand string) float64 {
		return (hits[stratum+"\t"+k+"\t"+cand] - hits[stratum+"\t"+k+"\t"+base]) / all[stratum]
	}
}

// betterFails are the shares of the draws of better candidates that fail, with which
// no fewer queries have a relevant document in the top k and with which fewer have,
// and the numbers of these candidates (D110).
func betterFails(t *testing.T, sets []string, stratum, queries string) (stay, fall float64, candidates [2]int) {
	t.Helper()
	var failed, draws [2]float64
	for _, set := range sets {
		change := recallHits(t, set)
		rows, at := recallTable(t, set+".tsv")
		for _, f := range rows {
			if f[at["kind"]] != "better" || f[at["stratum"]] != stratum || f[at["queries"]] != queries {
				continue
			}
			side := 0
			if change(stratum, f[at["k"]], f[at["baseline"]], f[at["candidate"]]) < 0 {
				side = 1
			}
			candidates[side]++
			for i, sum := range []*float64{&draws[side], &failed[side]} {
				n, err := strconv.ParseFloat(f[at[[]string{"draws", "failed"}[i]]], 64)
				if err != nil {
					t.Fatal(err)
				}
				*sum += n
			}
		}
	}
	return failed[0] / max(draws[0], 1), failed[1] / max(draws[1], 1), candidates
}

var recallMade = []string{"scifact", "arguana", "fiqa", "scidocs", "nfcorpus"}

// smaller is whether a kind of candidate is 5% worse than its baseline.
func smaller(kind string) bool { return kind == "worse" || kind == "lost" || kind == "holes" }

// says requires the document at path to hold the text.
func says(t *testing.T, path, text string) {
	t.Helper()
	if !strings.Contains(strings.ReplaceAll(string(document(t, path)), "\r\n", "\n"), text) {
		t.Errorf("%s does not say\n%s", path, text)
	}
}

// TestStatedRecallRule holds the numbers of D105 to the data that the rule was
// made on.
func TestStatedRecallRule(t *testing.T) {
	const log = "docs/DECISIONS.md"
	for _, row := range []struct{ kind, name string }{
		{"lost", "5% worse, one query in twenty loses all"}, {"holes", "5% worse, one document in twenty is gone"}, {"worse", "5% worse, part of the queries from a worse system"},
		{"equal", "as good, two systems mixed"}, {"few", "as good, 4% of the queries change"}, {"better", "5% better, part of the queries from a better system"},
	} {
		line := "  | " + row.name + " |"
		for _, n := range []string{"30", "50", "100", "300", "1000"} {
			c := recallRates(t, recallMade, func(_, _, kind, queries string) bool { return kind == row.kind && queries == n })
			line += fmt.Sprintf(" %s, %s |", c.passes(0), c.passes(1))
			if row.kind == "lost" && n == "50" {
				says(t, log, fmt.Sprintf("passed by nDCG's rule in %s of the draws of 50 queries", c.passes(1)))
			}
		}
		says(t, log, line+"\n")
	}
	of300, fall300, n := betterFails(t, recallMade, "more than five", "300")
	of1000, fall1000, _ := betterFails(t, recallMade, "more than five", "1000")
	says(t, log, fmt.Sprintf("On NFCorpus they are %d of %d, and %s of their draws of 300 queries and %s of those of 1,000 fail, against %s and %s of the %d others", n[1], n[0]+n[1], share(fall300, 1), share(fall1000, 1), share(of300, 1), share(of1000, 1), n[0]))
	same, other := idLines(t, "squad-train", ""), idLines(t, "squad-train", "new")
	says(t, log, fmt.Sprintf("the line came in %d of %d draws with other chunks, whether the IDs are numbers, hashes of the text or places, and in %d of %d with the same chunks", other[1], other[0], same[1], same[0]))
	fiqa, scidocs := idLines(t, "fiqa", ""), idLines(t, "scidocs", "")
	says(t, log, fmt.Sprintf("the line comes in %s and %s of the draws below", share(float64(fiqa[1]), float64(fiqa[0])), share(float64(scidocs[1]), float64(scidocs[0]))))
}

// idLines are the draws of TestRecallIDs and those in which the gate says that
// document IDs may have changed: with the same chunks for "", with other chunks for
// "new", or of these with one kind of IDs.
func idLines(t *testing.T, set, chunks string) [2]int {
	t.Helper()
	rows, at := recallTable(t, "ids-"+set+".tsv")
	var sum [2]int
	for _, f := range rows {
		same := f[at["baseline_chunks"]] == f[at["candidate_chunks"]]
		if same != (chunks == "") || !same && chunks != "new" && chunks != f[at["ids"]] {
			continue
		}
		for i, name := range []string{"draws", "said"} {
			n, err := strconv.Atoi(f[at[name]])
			if err != nil {
				t.Fatal(err)
			}
			sum[i] += n
		}
	}
	return sum
}

// recallHeld are the sets that had no part in the rule of D105 (D110). NQ and ESCI
// had one in the size of D113.
var recallHeld = []string{"nq", "wands", "esci"}

// missedRecall are the criteria of D108 to D113 that the counts miss, which
// docs/GATE.md and docs/DECISIONS.md name.
var missedRecall = map[string]bool{"D110, criterion 2 at 100, more than five": true, "D113, a loss of 0.06": true}

// meets requires a registered criterion to be met, or to be one of missedRecall.
func meets(t *testing.T, criterion string, met bool) {
	t.Helper()
	if met == missedRecall[criterion] {
		t.Errorf("%s: met is %v", criterion, met)
	}
}

// TestStatedRecallIDs holds the counts of D108 to its criteria and its result to
// them.
func TestStatedRecallIDs(t *testing.T) {
	var of []any
	for _, kind := range chunkIDs {
		c := idLines(t, "squad-dev", kind)
		meets(t, "D108, criterion 1, "+kind, float64(c[1]) >= 0.95*float64(c[0]))
		of = append(of, c[1], c[0])
	}
	same := idLines(t, "squad-dev", "")
	meets(t, "D108, criterion 2", float64(same[1]) <= 0.01*float64(same[0]))
	wands, esci := idLines(t, "wands", ""), idLines(t, "esci", "")
	says(t, "docs/DECISIONS.md", fmt.Sprintf("the line came in %d of %d draws where the IDs are numbers, %d of %d where they are hashes of the text and %d of %d where they are places, and with the same chunks in %d of %d. It came in %d of %d on WANDS and %d of %d on ESCI",
		append(of, same[1], same[0], wands[1], wands[0], esci[1], esci[0])...))
}

// TestStatedRecallRates holds the tables of docs/GATE.md and docs/DECISIONS.md to
// the counts of D110, and these to its criteria.
func TestStatedRecallRates(t *testing.T) {
	goodFails := map[string]float64{} // the highest share of the draws of a candidate as good that fail
	for _, s := range strata {
		of := func(kinds func(string) bool, n string) recallCount {
			return recallRates(t, recallHeld, func(stratum, _, kind, queries string) bool {
				return stratum == s.name && kinds(kind) && (queries == n || n == "")
			})
		}
		is := func(want string) func(string) bool { return func(kind string) bool { return kind == want } }
		worst := 0.0
		for _, row := range []struct {
			name  string
			kinds func(string) bool
		}{{"5% worse", smaller}, {"as good, two systems mixed", is("equal")}, {"as good, 4% of the queries change", is("few")}, {"5% better", is("better")}} {
			line, before := fmt.Sprintf("| %s | %s |", s.name, row.name), fmt.Sprintf("  | %s | %s |", s.name, row.name)
			kept := line // the same where the queries keep their documents
			for _, n := range []string{"30", "50", "100", "300", "1000"} {
				c := of(row.kinds, n)
				line += fmt.Sprintf(" %s, %s, %s |", c.passes(0), c.open(0), c.fails(0))
				before += fmt.Sprintf(" %s, %s, %s |", c.passes(1), c.open(1), c.fails(1))
				kept += fmt.Sprintf(" %s, %s, %s |", share(c.n[5], c.n[0]), share(c.n[0]-c.n[5]-c.n[2], c.n[0]), c.fails(0))
				passed, failed := c.n[1]/c.n[0], c.n[2]/c.n[0]
				goodFails[row.name] = max(goodFails[row.name], failed)
				if says100 := map[string]string{"as good, two systems mixed": "%s of those from one search system to another", "as good, 4% of the queries change": "%s of those that change 4%% of the questions"}[row.name]; s.name == "one" && n == "100" && says100 != "" {
					says(t, "docs/OWN-DATA.md", fmt.Sprintf(says100, c.open(0)))
				}
				switch row.name {
				case "5% worse":
					worst = max(worst, passed)
				case "5% better":
					if n == "100" {
						meets(t, "D110, criterion 2 at 100, "+s.name, passed >= 0.5)
					}
					if n == "300" {
						meets(t, "D110, criterion 2 at 300, "+s.name, passed >= 0.8)
					}
					stay, fall, candidates := betterFails(t, recallHeld, s.name, n)
					meets(t, "D110, criterion 3, better, "+s.name+", "+n, stay <= 0.01)
					if candidates[1] > 0 {
						says(t, "docs/DECISIONS.md", fmt.Sprintf("%s, %s queries: %s of the draws of the %d better candidates that leave more queries with nothing fail, and %s of those of the %d others", s.name, n, share(fall, 1), candidates[1], share(stay, 1), candidates[0]))
					}
				case "as good, 4% of the queries change":
					meets(t, "D110, criterion 4, "+s.name+", "+n, failed <= 0.025)
				default:
					meets(t, "D110, criterion 3, equal, "+s.name+", "+n, failed <= 0.05)
				}
			}
			if row.name != "as good, two systems mixed" {
				says(t, "docs/GATE.md", kept+"\n")
			}
			says(t, "docs/DECISIONS.md", "  "+line+"\n")
			says(t, "docs/DECISIONS.md", before+"\n")
		}
		all := of(smaller, "")
		// The same through the rule of D105 on the same documents.
		var by []any
		for _, n := range []string{"30", "50", "100", "300", "1000"} {
			c := of(smaller, n)
			by = append(by, share(c.n[5], c.n[0]))
		}
		says(t, "docs/DECISIONS.md", fmt.Sprintf(s.name+": %s, %s, %s, %s and %s, and %s together", append(by, share(all.n[5], all.n[0]))...))
		says(t, "docs/DECISIONS.md", fmt.Sprintf("%s in the group %s", share(all.most, 1), s.name))
		meets(t, "D110, criterion 1 over all, "+s.name, all.n[1] <= 0.025*all.n[0])
		meets(t, "D110, criterion 1 at each, "+s.name, worst <= 0.04)
	}
	// With one relevant document, the price of the rule on the same documents for one
	// search of a high Recall and one of a low, and the counts without the rule.
	var lost []any
	for _, s := range []struct{ set, system, k string }{{"nq", "hybrid", "20"}, {"esci", "alltext", "10"}} {
		rows, at := recallTable(t, s.set+".tsv")
		for _, f := range rows {
			if f[at["stratum"]] != "one" || f[at["kind"]] != "lost" || f[at["baseline"]] != s.system || f[at["k"]] != s.k || !slices.Contains([]string{"30", "50", "100"}, f[at["queries"]]) {
				continue
			}
			var n [3]float64
			for i, name := range []string{"kept_passed", "draws", "mean"} {
				var err error
				if n[i], err = strconv.ParseFloat(f[at[name]], 64); err != nil {
					t.Fatal(err)
				}
			}
			if lost = append(lost, share(n[0], n[1])); f[at["queries"]] == "100" {
				lost = append(lost, fmt.Sprintf("%.2f", n[2]))
			}
		}
	}
	says(t, "docs/GATE.md", fmt.Sprintf("passes in %s of the tries with 30 queries, %s with 50 and %s with 100 where Recall is %s, and in %s, %s and %s where it is %s", lost...))
	var worse, good []any
	for _, n := range []string{"30", "50", "100"} {
		of := func(kinds func(string) bool) recallCount {
			return recallRates(t, recallHeld, func(stratum, _, kind, queries string) bool {
				return stratum == "one" && kinds(kind) && queries == n
			})
		}
		worse, good = append(worse, of(smaller).passes(0)), append(good, of(func(kind string) bool { return kind == "few" }).passes(0))
	}
	says(t, "docs/GATE.md", fmt.Sprintf("%s, %s and %s of those that are 5%% worse, and %s, %s and %s of those as good", append(worse, good...)...))
	says(t, "docs/GATE.md", fmt.Sprintf("in at most %s of the tries where few queries change, and in %s where the results of two systems are mixed", share(goodFails["as good, 4% of the queries change"], 1), share(goodFails["as good, two systems mixed"], 1)))
}

// TestStatedRecallUnjudged holds the table of D109 to the counts and these to the
// criteria of D100: the draws of 100 queries that fail with the rule on unjudged
// documents, in the dataset where it does worst, after those that fail without it.
func TestStatedRecallUnjudged(t *testing.T) {
	for _, judged := range []string{"top", "given"} {
		for _, k := range []string{"10", "20"} {
			line := fmt.Sprintf("  | %s, %s |", map[string]string{"top": "the baseline's top k", "given": "as they are"}[judged], k)
			for _, truth := range []string{"better", "equal", "worse", "broken"} {
				var worst, before float64
				seen := false
				for _, set := range recallMade {
					rows, at := recallTable(t, "unjudged-"+set+".tsv")
					var draws, failed, turned float64
					for _, f := range rows {
						if f[at["truth"]] != truth || f[at["judged"]] != judged || f[at["k"]] != k || f[at["queries"]] != "100" {
							continue
						}
						for i, sum := range []*float64{&draws, &failed, &turned} {
							n, err := strconv.ParseFloat(f[at["draws"]+i], 64)
							if err != nil {
								t.Fatal(err)
							}
							*sum += n
						}
					}
					if draws == 0 || truth == "worse" && failed == 0 {
						continue
					}
					still, bad := (failed-turned)/draws, truth == "better" || truth == "equal"
					if truth == "worse" {
						still = (failed - turned) / failed
					}
					if !seen || bad == (still > worst) {
						worst, before, seen = still, failed/draws, true
					}
				}
				line += fmt.Sprintf(" %s, %s |", share(before, 1), share(worst, 1))
				name := fmt.Sprintf("D109, %s, %s judged, k %s", truth, judged, k)
				switch {
				case judged == "top" && truth == "better":
					meets(t, name, worst <= 0.025)
				case judged == "top" && truth == "equal":
					meets(t, name, worst <= 0.05)
				case judged == "given" && truth == "worse":
					meets(t, name, worst >= 0.9)
				}
			}
			says(t, "docs/DECISIONS.md", line+"\n")
		}
	}
}
