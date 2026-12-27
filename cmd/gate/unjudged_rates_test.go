package main

import (
	"cmp"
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
	"sync"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// judgedFirst is how many documents of the list to judge TestUnjudgedRates
// judges before it asks for the verdict again, the last being all.
var judgedFirst = []int{100, 300, math.MaxInt}

// taken is a query of a serving run and a candidate with the judgements of the
// serving run's first documents, and with those of the listed documents that
// stand in the list down to one place, whose number is listed.
type taken struct {
	listed              int
	all, only, relevant [2]float64   // nDCG@10 in the two runs: as the gate has it, on judged documents only, and with the candidate's unjudged documents relevant
	gains               [2][]float64 // the gain at each place of the two runs' top 10, or -1 for an unjudged document
	grades              []float64    // the judged grades above 0
}

// ndcg10 is nDCG@10 of the gains at each place, with an ideal ranking of all the
// gains in pool.
func ndcg10(gains, pool []float64) float64 {
	pool = slices.Clone(pool)
	slices.SortFunc(pool, func(a, b float64) int { return cmp.Compare(b, a) })
	sum := func(g []float64) (dcg float64) {
		for i, v := range g[:min(10, len(g))] {
			dcg += v / math.Log2(float64(i+2))
		}
		return dcg
	}
	if ideal := sum(pool); ideal > 0 {
		return sum(gains) / ideal
	}
	return 0
}

// supposed is the two runs' nDCG@10 with the unjudged documents of run r at
// place i at the gain that gain gives.
func (q taken) supposed(gain func(r, i int) float64) [2]float64 {
	pool, runs := slices.Clone(q.grades), [2][]float64{}
	for r, gains := range q.gains {
		runs[r] = slices.Clone(gains)
		for i, g := range gains {
			if g < 0 {
				runs[r][i] = gain(r, i)
				pool = append(pool, runs[r][i])
			}
		}
	}
	return [2]float64{ndcg10(runs[0], pool), ndcg10(runs[1], pool)}
}

// take returns the query by the place down to which the list is judged, from 0 to
// 10, or nil when the serving run found nothing. depth is how many of the serving run's documents are judged by
// full, and lowest the lowest grade above 0 of the dataset.
func take(full map[string]int, base, cand []eval.Hit, depth int, lowest float64) []taken {
	if len(base) == 0 {
		return nil
	}
	judged := map[string]int{}
	for _, h := range base[:min(depth, len(base))] {
		judged[h.DocID] = full[h.DocID]
	}
	first := len(judged)
	var out []taken
	for to := range 11 {
		for _, run := range [][]eval.Hit{base, cand} {
			for _, h := range run[:min(to, len(run))] {
				judged[h.DocID] = full[h.DocID]
			}
		}
		q := taken{listed: len(judged) - first}
		for _, g := range judged {
			if g > 0 {
				q.grades = append(q.grades, float64(g))
			}
		}
		for r, run := range [][]eval.Hit{base, cand} {
			q.all[r] = eval.NDCG(judged, run, 10)
			q.only[r] = eval.NDCG(judged, slices.DeleteFunc(slices.Clone(run), func(h eval.Hit) bool { _, ok := judged[h.DocID]; return !ok }), 10)
			for _, h := range run[:min(10, len(run))] {
				g := -1.0
				if v, ok := judged[h.DocID]; ok {
					g = float64(max(v, 0))
				}
				q.gains[r] = append(q.gains[r], g)
			}
		}
		q.relevant = q.supposed(func(r, _ int) float64 { return float64(r) * lowest })
		out = append(out, q)
	}
	return out
}

// drawn is a draw's query, by its place among the dataset's and by whether the
// two runs change places.
type drawn struct {
	query   int
	swapped bool
	to      []taken
}

// judgeList returns the queries of a draw with the first n documents of the list
// judged. The list goes by place and then by query, and holds a query that was
// drawn twice once.
func judgeList(draw []drawn, n int) []taken {
	at := map[[2]int]int{}
	key := func(d drawn) [2]int {
		if d.swapped {
			return [2]int{d.query, 1}
		}
		return [2]int{d.query, 0}
	}
	once := slices.Clone(draw)
	slices.SortFunc(once, func(a, b drawn) int { x, y := key(a), key(b); return slices.Compare(x[:], y[:]) })
	once = slices.CompactFunc(once, func(a, b drawn) bool { return key(a) == key(b) })
	left := n
list:
	for place := 1; place <= 10; place++ {
		for _, d := range once {
			if left -= d.to[place].listed - d.to[place-1].listed; left < 0 {
				break list
			}
			at[key(d)] = place
		}
	}
	out := make([]taken, len(draw))
	for i, d := range draw {
		out[i] = d.to[at[key(d)]]
	}
	return out
}

// verdictOf is the gate's verdict on the two runs' scores of a draw.
func verdictOf(draw []taken, score func(q taken) [2]float64) (string, float64) {
	pairs := make([]pair, len(draw))
	for i, q := range draw {
		s := score(q)
		pairs[i] = pair{drawIDs[i], s[0], s[1]}
	}
	rep := compare(pairs, nil, nil, nil, nil, defaults())
	return rep.Verdict, rep.Change
}

// unjudgedRules are the rules B to E of D100: whether a draw that fails is one
// that the queries cannot tell of, for its unjudged documents.
var unjudgedRules = []func(draw []taken) bool{
	func(draw []taken) bool {
		_, change := verdictOf(draw, func(q taken) [2]float64 { return q.only })
		return printed(change) >= 0
	},
	func(draw []taken) bool {
		v, _ := verdictOf(draw, func(q taken) [2]float64 { return q.only })
		return v != fail
	},
	func(draw []taken) bool {
		var sum, n [10]float64
		for _, q := range draw {
			for i, g := range q.gains[0] {
				if g >= 0 {
					sum[i], n[i] = sum[i]+g, n[i]+1
				}
			}
		}
		v, _ := verdictOf(draw, func(q taken) [2]float64 {
			return q.supposed(func(_, i int) float64 { return sum[i] / max(n[i], 1) })
		})
		return v != fail
	},
	func(draw []taken) bool {
		v, _ := verdictOf(draw, func(q taken) [2]float64 { return q.relevant })
		return v != fail
	},
}

// TestUnjudgedRates measures what D100 registers on the runs that
// scripts/gate-unjudged.py and scripts/gate-products.py write, one directory for
// each dataset, and writes results/gate-verdicts/unjudged-SET.tsv. A line has an
// ordered pair of two systems, or an exchange of the two, the documents of the
// serving run that are judged, the length of the runs and the queries of a draw.
// Then come the draws, those that pass and those that fail by rule A, and for
// each other rule the draws that it turns from a failure into "cannot tell", and
// how many of these pass and fail by the same rule once the first 100 and 300
// documents of the list and all of them are judged:
//
//	RL_UNJUDGED_RATES=../retrieval-lab-data/unjudged/nfcorpus go test -run TestUnjudgedRates -v ./cmd/gate
func TestUnjudgedRates(t *testing.T) {
	dir := os.Getenv("RL_UNJUDGED_RATES")
	if dir == "" {
		t.Skip("set RL_UNJUDGED_RATES to a directory of runs to measure the rates of D100")
	}
	const draws = 200
	full, err := read(filepath.Join(dir, "qrels.txt"), eval.ReadQrels)
	if err != nil {
		t.Fatal(err)
	}
	lowest := math.Inf(1)
	for _, judged := range full {
		for _, g := range judged {
			if g > 0 {
				lowest = min(lowest, float64(g))
			}
		}
	}
	qids := slices.Sorted(maps.Keys(full))
	paths, err := filepath.Glob(filepath.Join(dir, "*.run"))
	if err != nil || len(paths) != 6 {
		t.Fatalf("%d runs in %s, %v", len(paths), dir, err)
	}
	var systems []string
	runs := map[string][][]eval.Hit{}
	for _, path := range paths {
		run, err := read(path, eval.ReadRun)
		if err != nil {
			t.Fatal(err)
		}
		s := strings.TrimSuffix(filepath.Base(path), ".run")
		systems = append(systems, s)
		for _, qid := range qids {
			runs[s] = append(runs[s], eval.Ranked(run[qid]))
		}
	}
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for _, depth := range []int{10, 20} {
		for _, length := range []int{100, 10} {
			pairOf := map[[2]string][][]taken{}
			var wg sync.WaitGroup
			for _, x := range systems {
				for _, y := range systems {
					if x == y {
						continue
					}
					queries := make([][]taken, len(qids))
					pairOf[[2]string{x, y}] = queries
					wg.Go(func() {
						for i, qid := range qids {
							b, c := runs[x][i], runs[y][i]
							queries[i] = take(full[qid], b[:min(length, len(b))], c[:min(length, len(c))], depth, lowest)
						}
					})
				}
			}
			wg.Wait()
			for _, x := range systems {
				for _, y := range systems {
					if x == y {
						continue
					}
					pairs := make([]pair, len(qids))
					for i, qid := range qids {
						pairs[i] = pair{qid, eval.NDCG(full[qid], runs[x][i], 10), eval.NDCG(full[qid], runs[y][i], 10)}
					}
					sum := summarize(pairs, defaults().drop, level)
					measure := func(side string, one, other [][]taken) {
						for _, n := range []int{50, 100, 300} {
							key := fmt.Sprintf("%s\t%s\t%s\t%s\t%.4f\t%+.4f\t%d\t%d\t%d\t%d", filepath.Base(dir), x, y, side, sum.Baseline, sum.Change, depth, length, n, draws)
							cells.run(key, func(r *rand.Rand) []int {
								counts := make([]int, 2+7*len(unjudgedRules))
								for range draws {
									var draw []drawn
									for len(draw) < n {
										from, i := one, r.IntN(len(qids))
										swap := r.IntN(2) == 1 && side == "exchange"
										if swap {
											from = other
										}
										if one[i] != nil && other[i] != nil {
											draw = append(draw, drawn{i, swap, from[i]})
										}
									}
									all := func(q taken) [2]float64 { return q.all }
									start := judgeList(draw, 0)
									v, _ := verdictOf(start, all)
									if v == pass {
										counts[0]++
									}
									if v != fail {
										continue
									}
									counts[1]++
									for j, turns := range unjudgedRules {
										if !turns(start) {
											continue
										}
										c := counts[2+7*j:]
										c[0]++
										for p, first := range judgedFirst {
											judged := judgeList(draw, first)
											v, _ := verdictOf(judged, all)
											if v == pass {
												c[2*p+1]++
											} else if v == fail && !turns(judged) {
												c[2*p+2]++
											}
										}
									}
								}
								return counts
							})
						}
					}
					one, other := pairOf[[2]string{x, y}], pairOf[[2]string{y, x}]
					measure(sideOf(sum), one, one)
					if x < y {
						measure("exchange", one, other)
					}
				}
			}
		}
	}
	header := "dataset\tbaseline\tcandidate\ttruth\tmean\tchange\tjudged\tlength\tqueries\tdraws\tpassed\tfailed"
	for _, rule := range "BCDE" {
		header += fmt.Sprintf("\t%[1]c_turned\t%[1]c_pass100\t%[1]c_fail100\t%[1]c_pass300\t%[1]c_fail300\t%[1]c_pass\t%[1]c_fail", rule)
	}
	cells.write(t, "unjudged-"+filepath.Base(dir)+".tsv", header)
}

// TestStatedUnjudgedRates holds the tables of docs/DECISIONS.md and docs/GATE.md
// on unjudged documents to results/gate-verdicts, the choice of the rule to
// D100's criteria, and the case it starts from to the way out it promises.
func TestStatedUnjudgedRates(t *testing.T) {
	const log, page = "docs/DECISIONS.md", "docs/GATE.md"
	states := func(path, text string) {
		t.Helper()
		if !strings.Contains(string(document(t, path)), text) {
			t.Errorf("%s does not say %q", path, text)
		}
	}
	percent := func(n, of int) string { return fmt.Sprintf("%.1f%%", 100*float64(n)/float64(of)) }
	// sum adds the columns up over the lines of the sets with the truth, the
	// documents judged, the length of the runs and the queries of a draw.
	sum := func(sets []string, truth, judged, length, queries string) map[string]int {
		total := map[string]int{}
		for _, set := range sets {
			b, err := os.ReadFile(filepath.Join(verdictResults, "unjudged-"+set+".tsv"))
			if err != nil {
				t.Fatal(err)
			}
			lines := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")
			names := strings.Split(lines[0], "\t")
			for _, line := range lines[1:] {
				f := strings.Split(line, "\t")
				if f[3] != truth || f[6] != judged || f[7] != length || f[8] != queries {
					continue
				}
				for i := 9; i < len(f); i++ {
					n, err := strconv.Atoi(f[i])
					if err != nil {
						t.Fatal(err)
					}
					total[names[i]] += n
				}
			}
		}
		return total
	}
	five := []string{"scifact", "nfcorpus", "arguana", "scidocs", "fiqa"}
	fails := func(n map[string]int, rule string) int { return n["failed"] - n[rule+"_turned"] }
	for _, rule := range []string{"A", "B", "C", "D", "E"} {
		row, meets := "", true
		for _, truth := range []string{"better", "exchange"} {
			for _, length := range []string{"100", "10"} {
				most, of := 0, 1
				for _, set := range five {
					if n := sum([]string{set}, truth, "10", length, "100"); fails(n, rule)*of > most*n["draws"] {
						most, of = fails(n, rule), n["draws"]
					}
				}
				row += " " + percent(most, of) + " |"
				meets = meets && float64(most) <= map[string]float64{"better": 0.025, "exchange": 0.05}[truth]*float64(of)
			}
		}
		for _, length := range []string{"100", "10"} {
			n := sum(five, "worse", "10", length, "100")
			row += " " + percent(fails(n, rule), n["draws"]) + " |"
		}
		if meets != (rule == "D" || rule == "E") {
			t.Errorf("rule %s meets both criteria: %v", rule, meets)
		}
		states(log, "| "+rule+" |"+row+"\n")
	}
	// What the list settles, of the draws that rule D turns.
	settled := func(path string, sets []string, name, truth, queries string) {
		n := sum(sets, truth, "10", "100", queries)
		of := n["D_turned"]
		states(path, fmt.Sprintf("| %s | %s | %s, %s | %s, %s | %s, %s |", name, percent(of, n["failed"]),
			percent(n["D_pass100"], of), percent(n["D_fail100"], of), percent(n["D_pass300"], of), percent(n["D_fail300"], of), percent(n["D_pass"], of), percent(n["D_fail"], of)))
	}
	for _, truth := range [][2]string{{"better", "better"}, {"exchange", "equal"}, {"worse", "worse"}} {
		for _, queries := range []string{"50", "100", "300"} {
			settled(log, five, truth[1]+", "+queries+" queries", truth[0], queries)
			settled(log, []string{"wands"}, "WANDS, "+truth[1]+", "+queries+" queries", truth[0], queries)
		}
	}
	for truth, most := range map[string]float64{"better": 0.025, "exchange": 0.05} {
		for _, length := range []string{"100", "10"} {
			if n := sum([]string{"wands"}, truth, "10", length, "100"); float64(fails(n, "D")) > most*float64(n["draws"]) {
				t.Errorf("WANDS, runs of %s: %d of %d %s draws fail by rule D, above the criterion", length, fails(n, "D"), n["draws"], truth)
			}
		}
	}
	// docs/GATE.md has the better ones that pass and the worse ones that fail.
	short := func(n, of int) string {
		if p := 100 * float64(n) / float64(of); p >= 9.95 {
			return fmt.Sprintf("%.0f%%", p)
		}
		return percent(n, of)
	}
	for _, c := range []struct {
		name, truth, verdict string
		sets                 []string
	}{{"better ones that pass, five collections", "better", "pass", five}, {"better ones that pass, WANDS", "better", "pass", []string{"wands"}},
		{"worse ones that fail, five collections", "worse", "fail", five}, {"worse ones that fail, WANDS", "worse", "fail", []string{"wands"}}} {
		row := "| " + c.name + " |"
		for _, queries := range []string{"50", "100", "300"} {
			n := sum(c.sets, c.truth, "10", "100", queries)
			row += fmt.Sprintf(" %s, %s |", short(n["D_"+c.verdict+"300"], n["D_turned"]), short(n["D_"+c.verdict], n["D_turned"]))
		}
		states(page, row)
	}
	deeper := map[string]string{}
	for _, truth := range []string{"better", "exchange", "worse"} {
		n := sum(five, truth, "20", "100", "100")
		deeper[truth] = fmt.Sprintf("%s to %s", percent(n["failed"], n["draws"]), percent(fails(n, "D"), n["draws"]))
	}
	states(log, fmt.Sprintf("the better ones that fail go from %s, the equal ones from %s and the worse ones from %s", deeper["better"], deeper["exchange"], deeper["worse"]))
	better, wands := sum(five, "better", "10", "100", "100"), sum([]string{"wands"}, "better", "10", "100", "100")
	if states(page, fmt.Sprintf("failed %s of the better candidates on five public collections, and all of them on", short(better["failed"], better["draws"]))); wands["failed"] != wands["draws"] {
		t.Errorf("%d of %d better draws of WANDS fail by rule A, not all", wands["failed"], wands["draws"])
	}
	// The case that D100 starts from: a line of its table for each candidate that
	// passes by the full qrels, each of which has a list to judge.
	b, err := os.ReadFile(filepath.Join(verdictResults, "unjudged-case.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
		if f := strings.Split(line, "\t"); f[3] == pass {
			states(log, fmt.Sprintf("| %s to %s | %s [%s, %s] | %s | %s | %s | %s |", f[1], f[2], f[4], f[5], f[6], f[7], f[8], f[9], f[10]))
			if f[7] != cannotTell || f[8] == "0" {
				t.Errorf("%s to %s: %s, %s documents to judge", f[1], f[2], f[7], f[8])
			}
		}
	}
}

// TestUnjudgedCase runs the command itself on the case that D100 starts from:
// the serving run's top 10 judged, for each ordered pair of BM25, TF-IDF, LSA and
// their mix on one dataset. It judges the first 300 documents of the report's list
// from the full qrels, then all of them, runs the same command again each time and
// writes the verdicts, beside that of the full qrels, to
// results/gate-verdicts/unjudged-case.tsv. A query for which a system found nothing
// has the line that says so:
//
//	RL_UNJUDGED_CASE=../retrieval-lab-data/unjudged/nfcorpus go test -run TestUnjudgedCase -v ./cmd/gate
func TestUnjudgedCase(t *testing.T) {
	dir := os.Getenv("RL_UNJUDGED_CASE")
	if dir == "" {
		t.Skip("set RL_UNJUDGED_CASE to a directory of runs to judge the case of D100")
	}
	full, err := read(filepath.Join(dir, "qrels.txt"), eval.ReadQrels)
	if err != nil {
		t.Fatal(err)
	}
	systems := []string{"bm25", "tfidf", "lsa", "mix"}
	runs, contents := map[string]eval.Run{}, map[string]string{}
	for _, s := range systems {
		b, err := os.ReadFile(filepath.Join(dir, s+".run"))
		if err != nil {
			t.Fatal(err)
		}
		if runs[s], err = eval.ReadRun(strings.NewReader(string(b))); err != nil {
			t.Fatal(err)
		}
		contents[s] = string(b)
		for _, qid := range missing(full, runs[s]) {
			contents[s] += qid + " Q0 none 1 0 none\n"
		}
	}
	f := files(t, contents)
	out := "dataset\tbaseline\tcandidate\tfull\tchange\tlow\thigh\tfirst\tto_judge\tafter_300\tafter_all\n"
	for _, x := range systems {
		for _, y := range systems {
			if x == y {
				continue
			}
			judge := func(qrels string) report {
				code, rep, summary := gateRun(t, map[string]string{"qrels": files(t, map[string]string{"q": qrels})["q"], "baseline": f[x], "candidate": f[y]})
				lines := strings.Split(strings.TrimSpace(summary), "\n")
				if t.Logf("%s to %s: %s", x, y, lines[len(lines)-1]); code == 1 {
					t.FailNow()
				}
				return rep
			}
			known, all := "", ""
			for _, qid := range slices.Sorted(maps.Keys(full)) {
				for doc, g := range full[qid] {
					all += fmt.Sprintf("%s 0 %s %d\n", qid, doc, g)
				}
				for _, h := range eval.Ranked(runs[x][qid])[:min(10, len(runs[x][qid]))] {
					known += fmt.Sprintf("%s 0 %s %d\n", qid, h.DocID, full[qid][h.DocID])
				}
			}
			truth, first := judge(all), judge(known)
			after := map[int]string{}
			for i, u := range first.ToJudge {
				known += fmt.Sprintf("%s 0 %s %d\n", u.QID, u.Document, full[u.QID][u.Document])
				if n := i + 1; n == 300 || n == len(first.ToJudge) {
					after[n] = judge(known).Verdict
				}
			}
			n := len(first.ToJudge)
			out += fmt.Sprintf("%s\t%s\t%s\t%s\t%+.4f\t%+.4f\t%+.4f\t%s\t%d\t%s\t%s\n", filepath.Base(dir), x, y,
				truth.Verdict, truth.Change, truth.Interval[0], truth.Interval[1], first.Verdict, n, cmp.Or(after[300], "-"), cmp.Or(after[n], "-"))
		}
	}
	if err := os.WriteFile(filepath.Join(verdictResults, "unjudged-case.tsv"), []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
}
