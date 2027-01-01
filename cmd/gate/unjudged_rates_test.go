package main

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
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
	gains               [2][]float64 // the gain at each place of the two runs' top 10, or -1-j for the unjudged document j
	better              []int        // the better place of each unjudged document of the two, from 0
	grades              []float64    // the judged grades above 0
	known, lost         int          // the relevant documents in the serving run's top 10, and those of them that the candidate's lacks
	graded0             bool         // whether a judged document has a grade of 0 or below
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

// supposed is the two runs' nDCG@10 with each unjudged document at the gain that
// gain gives for the better of its places.
func (q taken) supposed(gain func(place int) float64) [2]float64 {
	if len(q.gains[1]) == 0 { // without results the query keeps its scores (D103)
		return q.all
	}
	pool := slices.Clone(q.grades)
	for _, place := range q.better {
		pool = append(pool, gain(place))
	}
	var out [2]float64
	for r, gains := range q.gains {
		gains = slices.Clone(gains)
		for i, g := range gains {
			if g < 0 {
				gains[i] = gain(q.better[int(-1-g)])
			}
		}
		out[r] = ndcg10(gains, pool)
	}
	return out
}

// firstJudged is the judgements by full of the first depth documents of base, or
// nil when it found nothing.
func firstJudged(full map[string]int, base []eval.Hit, depth int) map[string]int {
	if len(base) == 0 {
		return nil
	}
	judged := map[string]int{}
	for _, h := range base[:min(depth, len(base))] {
		judged[h.DocID] = full[h.DocID]
	}
	return judged
}

// take returns the query by the place down to which the list is judged from full,
// from 0 to last, when judged is known before. lowest is the lowest grade above 0
// of the dataset.
func take(full, judged map[string]int, base, cand []eval.Hit, last int, lowest float64) []taken {
	judged = maps.Clone(judged)
	first := len(judged)
	var out []taken
	for to := range last + 1 {
		for _, run := range [][]eval.Hit{base, cand} {
			for _, h := range run[:min(to, len(run))] {
				if _, ok := judged[h.DocID]; !ok {
					judged[h.DocID] = full[h.DocID]
				}
			}
		}
		q := taken{listed: len(judged) - first}
		for _, g := range judged {
			if g > 0 {
				q.grades = append(q.grades, float64(g))
			} else {
				q.graded0 = true
			}
		}
		fresh := map[string]int{}
		for r, run := range [][]eval.Hit{base, cand} {
			q.all[r] = eval.NDCG(judged, run, 10)
			q.only[r] = eval.NDCG(judged, slices.DeleteFunc(slices.Clone(run), func(h eval.Hit) bool { _, ok := judged[h.DocID]; return !ok }), 10)
			for i, h := range run[:min(10, len(run))] {
				if g, ok := judged[h.DocID]; ok {
					q.gains[r] = append(q.gains[r], float64(max(g, 0)))
					continue
				}
				j, seen := fresh[h.DocID]
				if !seen {
					j = len(q.better)
					fresh[h.DocID], q.better = j, append(q.better, i)
				}
				q.better[j] = min(q.better[j], i)
				q.gains[r] = append(q.gains[r], float64(-1-j))
			}
		}
		for _, h := range base[:min(10, len(base))] {
			if judged[h.DocID] > 0 {
				q.known++
				if !slices.ContainsFunc(cand[:min(10, len(cand))], func(c eval.Hit) bool { return c.DocID == h.DocID }) {
					q.lost++
				}
			}
		}
		// Where the serving run's top 10 is judged, all of these are the candidate's.
		q.relevant = q.supposed(func(int) float64 { return lowest })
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

// reportOf is the gate's report on the two runs' scores of a draw.
func reportOf(draw []taken, score func(q taken) [2]float64) report {
	pairs := make([]pair, len(draw))
	for i, q := range draw {
		s := score(q)
		pairs[i] = pair{drawIDs[i], s[0], s[1]}
	}
	return compare(pairs, nil, nil, nil, nil, defaults())
}

// verdictOf is the verdict of reportOf, and the change in the mean.
func verdictOf(draw []taken, score func(q taken) [2]float64) (string, float64) {
	rep := reportOf(draw, score)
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
	func(draw []taken) bool { return byPlace(draw, false) != fail },
	func(draw []taken) bool {
		v, _ := verdictOf(draw, func(q taken) [2]float64 { return q.relevant })
		return v != fail
	},
}

// byPlace is the verdict of rule D's second comparison, or with every of D3's,
// whose average at a place is over every document of the serving run there.
func byPlace(draw []taken, every bool) string {
	var sum, n [10]float64
	for _, q := range draw {
		for i, g := range q.gains[0] {
			if g >= 0 {
				sum[i] += g
			}
			if g >= 0 || every {
				n[i]++
			}
		}
	}
	v, _ := verdictOf(draw, func(q taken) [2]float64 {
		return q.supposed(func(i int) float64 { return sum[i] / max(n[i], 1) })
	})
	return v
}

// servingShare is the share of the serving run's top 10 that is unjudged, as the
// summary has it.
func servingShare(draw []taken) float64 { return shareOf(draw, 0) }

// shareOf is the same of one of the two runs.
func shareOf(draw []taken, run int) float64 {
	share := 0.0
	for _, q := range draw {
		if len(q.gains[run]) == 0 {
			share++
			continue
		}
		share += float64(q.unjudgedIn(run)) / float64(len(q.gains[run]))
	}
	return share / float64(len(draw))
}

// unjudgedIn is the number of unjudged documents in the top 10 of one of the two runs.
func (q taken) unjudgedIn(run int) int {
	n := 0
	for _, g := range q.gains[run] {
		if g < 0 {
			n++
		}
	}
	return n
}

// collection is a dataset with the runs of six systems, ranked, by query in the
// order of qids, and the qrels as they are.
type collection struct {
	name    string
	full    eval.Qrels
	qids    []string
	systems []string
	runs    map[string][][]eval.Hit
	docs    []string // the documents that any of the runs holds
}

func readCollection(t *testing.T, dir string) collection {
	t.Helper()
	full, err := read(filepath.Join(dir, "qrels.txt"), eval.ReadQrels)
	if err != nil {
		t.Fatal(err)
	}
	c := collection{name: filepath.Base(dir), full: full, qids: slices.Sorted(maps.Keys(full)), runs: map[string][][]eval.Hit{}}
	held := map[string]bool{}
	paths, err := filepath.Glob(filepath.Join(dir, "*.run"))
	if err != nil || len(paths) == 0 {
		t.Fatalf("%d runs in %s, %v", len(paths), dir, err)
	}
	for _, path := range paths {
		run, err := read(path, eval.ReadRun)
		if err != nil {
			t.Fatal(err)
		}
		s := strings.TrimSuffix(filepath.Base(path), ".run")
		c.systems = append(c.systems, s)
		for _, qid := range c.qids {
			c.runs[s] = append(c.runs[s], eval.Ranked(run[qid]))
			for _, h := range run[qid] {
				held[h.DocID] = true
			}
		}
	}
	c.docs = slices.Sorted(maps.Keys(held))
	return c
}

// change is the summary of the two runs' nDCG@10 by the full qrels.
func (c collection) change(base, cand [][]eval.Hit) summary {
	pairs := make([]pair, len(c.qids))
	for i, qid := range c.qids {
		pairs[i] = pair{qid, eval.NDCG(c.full[qid], base[i], 10), eval.NDCG(c.full[qid], cand[i], 10)}
	}
	return summarize(pairs, defaults().drop, level)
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
	c := readCollection(t, dir)
	full, qids, systems, runs := c.full, c.qids, c.systems, c.runs
	lowest := math.Inf(1)
	for _, judged := range full {
		for _, g := range judged {
			if g > 0 {
				lowest = min(lowest, float64(g))
			}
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
							if judged := firstJudged(full[qid], b, depth); judged != nil {
								queries[i] = take(full[qid], judged, b[:min(length, len(b))], c[:min(length, len(c))], 10, lowest)
							}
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
					sum := c.change(runs[x], runs[y])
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

// TestStatedUnjudgedRates holds the tables of docs/DECISIONS.md on unjudged
// documents to results/gate-verdicts, the choice of the rule to
// D100's criteria, and the case it starts from to the way out it promises.
func TestStatedUnjudgedRates(t *testing.T) {
	const log = "docs/DECISIONS.md"
	states := func(path, text string) {
		t.Helper()
		if !strings.Contains(strings.ReplaceAll(string(document(t, path)), "\r\n", "\n"), text) {
			t.Errorf("%s does not say %q", path, text)
		}
	}
	percent := func(n, of int) string { return fmt.Sprintf("%.1f%%", 100*float64(n)/float64(of)) }
	// sum adds the columns up over the lines of the sets with the truth, the
	// documents judged, the length of the runs and the queries of a draw.
	sum := func(sets []string, truth, judged, length, queries string) map[string]int {
		total := map[string]int{}
		for _, set := range sets {
			if !strings.HasPrefix(set, "rule-") && (judged == "given" || truth == "broken") {
				set = "given-" + set
			}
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
	// Criterion 3, on the qrels as they are: of the worse draws that fail by rule
	// A, those that still fail, in the dataset with the fewest.
	keeps := func(sets []string, rule, length string) float64 {
		least := 1.0
		for _, set := range sets {
			n := sum([]string{set}, "worse", "given", length, "100")
			least = min(least, float64(fails(n, rule))/float64(n["failed"]))
		}
		return 100 * least
	}
	for _, rule := range []string{"D", "D2", "D3"} {
		long, cut := keeps(five, rule, "100"), keeps(five, rule, "10")
		if (min(long, cut) >= 90) != (rule == "D2") {
			t.Errorf("rule %s keeps %.1f%% and %.1f%%", rule, long, cut)
		}
		states(log, fmt.Sprintf("| %s | %.1f%% | %.1f%% | %.1f%% | %.1f%% |\n", rule, long, cut, keeps([]string{"wands"}, rule, "100"), keeps([]string{"wands"}, rule, "10")))
	}
	for _, judged := range []string{"10", "given"} {
		n, w := sum(five, "broken", judged, "100", "100"), sum([]string{"wands"}, "broken", judged, "100", "100")
		states(log, fmt.Sprintf("| %s | %s, %s, %s | %s, %s, %s |\n", map[string]string{"10": "the serving run's top 10", "given": "as they are"}[judged],
			percent(n["failed"], n["draws"]), percent(fails(n, "D"), n["draws"]), percent(fails(n, "D2"), n["draws"]),
			percent(w["failed"], w["draws"]), percent(fails(w, "D"), w["draws"]), percent(fails(w, "D2"), w["draws"])))
	}
	// D102: the draws that fail with the exception, in the dataset with the most of
	// better and equal ones and the fewest of the others. It misses criterion 2.
	for _, judged := range []string{"10", "given"} {
		for _, length := range []string{"100", "10"} {
			row, meets := "", true
			for _, truth := range []string{"better", "exchange", "worse", "broken"} {
				var worst float64
				for i, set := range five {
					n := sum([]string{"rule-" + set}, truth, judged, length, "100")
					share := 100 * float64(fails(n, "rule")) / float64(n["draws"])
					if truth == "worse" {
						share = 100 * float64(fails(n, "rule")) / float64(n["failed"])
					}
					if i == 0 || (truth == "better" || truth == "exchange") == (share > worst) {
						worst = share
					}
				}
				row += fmt.Sprintf(" %.1f%% |", worst)
				meets = meets && !(truth == "better" && worst > 2.5 || truth == "exchange" && worst > 5 || truth == "worse" && judged == "given" && worst < 90 || truth == "broken" && worst < 99)
			}
			if meets != (judged == "given") {
				t.Errorf("%s, runs of %s: meets the criteria %v", judged, length, meets)
			}
			states(log, fmt.Sprintf("| %s, %s |%s\n", map[string]string{"10": "the serving run's top 10", "given": "as they are"}[judged], length, row))
		}
	}
	// ESCI, read once for D2: for each kind of candidate the most of its draws that may
	// fail, and the least of those that fail by rule A.
	for _, judged := range []string{"10", "given"} {
		for _, length := range []string{"100", "10"} {
			row := ""
			for truth, most := range []struct {
				name        string
				most, least float64 // of the draws, and of those that fail by rule A
			}{{"better", 0.025, 0}, {"exchange", 0.05, 0}, {"worse", 1, 0.9}, {"broken", 1, 0}} {
				n := sum([]string{"rule-esci"}, most.name, judged, length, "100")
				still := float64(fails(n, "D2"))
				row += fmt.Sprintf(" %s, %s |", percent(n["failed"], n["draws"]), percent(fails(n, "D2"), n["draws"]))
				if judged == "10" && truth < 2 && still > most.most*float64(n["draws"]) || judged == "given" && still < most.least*float64(n["failed"]) {
					t.Errorf("ESCI, %s, runs of %s, %s: %v draws fail by D2", judged, length, most.name, still)
				}
			}
			states(log, fmt.Sprintf("| %s, %s |%s\n", map[string]string{"10": "the serving run's top 10", "given": "as they are"}[judged], length, row))
		}
	}
	before := sum([]string{"rule-esci"}, "better", "10", "100", "100")
	states("docs/GATE.md", fmt.Sprintf("gate-v0.5.0 fails %.0f%% of the better candidates", 100*float64(before["failed"])/float64(before["draws"])))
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
	better, wands := sum(five, "better", "10", "100", "100"), sum([]string{"wands"}, "better", "10", "100", "100")
	if states("CHANGELOG.md", fmt.Sprintf("gate-v0.5.0 failed %.0f%% of the better candidates on five public collections and all of them on", 100*float64(better["failed"])/float64(better["draws"]))); wands["failed"] != wands["draws"] {
		t.Errorf("%d of %d better draws of WANDS fail by rule A, not all", wands["failed"], wands["draws"])
	}
	// The case that D100 starts from: a line of its table for each candidate that
	// passes by the full qrels and each broken one, all of which have a list to
	// judge.
	b, err := os.ReadFile(filepath.Join(verdictResults, "unjudged-case.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
		if f := strings.Split(line, "\t"); f[3] == pass || strings.HasSuffix(f[2], "random") {
			states(log, fmt.Sprintf("| %s to %s | %s [%s, %s] | %s | %s | %s | %s | %s of %s |", f[1], f[2], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12]))
			if f[7] != cannotTell || f[8] == "0" {
				t.Errorf("%s to %s: %s, %s documents to judge", f[1], f[2], f[7], f[8])
			}
		}
	}
}

// cellDraws is the number of draws in a cell of D100 and D102.
const cellDraws = 200

// measure adds the cells of the serving run x and a candidate y, whose documents
// are cand, with the serving run's first documents judged, or with the qrels as
// they are for judged "given". In an exchange the two change places for a query of
// a draw with probability 1/2. count takes the draws that fail by rule A, whose
// number stands before its counts.
func (c collection) measure(cells *seasonCells, x, y, side, judged string, base, cand [][]eval.Hit, exchange bool, columns int, count func(draw []taken, counts []int)) {
	sum := c.change(base, cand)
	if side == "" {
		side = sideOf(sum)
	}
	known := func(i int, base []eval.Hit) map[string]int {
		if judged == "given" {
			return c.full[c.qids[i]]
		}
		return firstJudged(c.full[c.qids[i]], base, 10)
	}
	for _, length := range []int{100, 10} {
		cut := func(hits []eval.Hit) []eval.Hit { return hits[:min(length, len(hits))] }
		var queries [][2]taken
		for i, qid := range c.qids {
			b, d := base[i], cand[i]
			one, other := known(i, b), known(i, d)
			if one == nil || exchange && other == nil {
				continue
			}
			q := [2]taken{take(c.full[qid], one, cut(b), cut(d), 0, 1)[0]}
			if exchange {
				q[1] = take(c.full[qid], other, cut(d), cut(b), 0, 1)[0]
			}
			queries = append(queries, q)
		}
		for _, n := range []int{50, 100, 300} {
			key := fmt.Sprintf("%s\t%s\t%s\t%s\t%.4f\t%+.4f\t%s\t%d\t%d\t%d", c.name, x, y, side, sum.Baseline, sum.Change, judged, length, n, cellDraws)
			cells.run(key, func(r *rand.Rand) []int {
				counts := make([]int, 2+columns)
				for range cellDraws {
					draw := make([]taken, n)
					for i := range draw {
						q := queries[r.IntN(len(queries))]
						draw[i] = q[0]
						if exchange && r.IntN(2) == 1 {
							draw[i] = q[1]
						}
					}
					v, _ := verdictOf(draw, func(q taken) [2]float64 { return q.all })
					if v == pass {
						counts[0]++
					}
					if v == fail {
						counts[1]++
						count(draw, counts[2:])
					}
				}
				return counts
			})
		}
	}
}

// broken is the serving run base with random documents of the six runs in place
// of the results of one in every queries.
func (c collection) broken(r *rand.Rand, base [][]eval.Hit, every int) [][]eval.Hit {
	cand := slices.Clone(base)
	for i, q := range r.Perm(len(cand)) {
		if i%every != 0 {
			continue
		}
		cand[q] = nil
		for place, d := range r.Perm(len(c.docs))[:100] {
			cand[q] = append(cand[q], eval.Hit{DocID: c.docs[d], Score: float64(-place)})
		}
	}
	return cand
}

const cellHeader = "dataset\tbaseline\tcandidate\ttruth\tmean\tchange\tjudged\tlength\tqueries\tdraws\tpassed\tfailed"

// TestUnjudgedGiven measures what D100 adds: with the qrels as they are, every
// ordered pair of two systems, and with them and with the serving run's top 10
// judged, a candidate that is the serving run with random documents for every
// query or for half of them. It writes results/gate-verdicts/unjudged-given-SET.tsv,
// whose lines are those of TestUnjudgedRates up to the draws that fail by rule A,
// with "given" for qrels as they are, and then have the draws that D, D2 and D3
// turn into "cannot tell":
//
//	RL_UNJUDGED_GIVEN=../retrieval-lab-data/unjudged/nfcorpus go test -run TestUnjudgedGiven -v ./cmd/gate
func TestUnjudgedGiven(t *testing.T) {
	dir := os.Getenv("RL_UNJUDGED_GIVEN")
	if dir == "" {
		t.Skip("set RL_UNJUDGED_GIVEN to a directory of runs to measure the rates of D100 with the qrels as they are")
	}
	c := readCollection(t, dir)
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	count := func(draw []taken, counts []int) {
		if byPlace(draw, false) != fail {
			counts[0]++
			if servingShare(draw) <= mostUnjudged {
				counts[1]++
			}
		}
		if byPlace(draw, true) != fail {
			counts[2]++
		}
	}
	r := rand.New(rand.NewPCG(100, 1))
	for _, x := range c.systems {
		for _, y := range c.systems {
			if x != y {
				c.measure(cells, x, y, "", "given", c.runs[x], c.runs[y], false, 3, count)
			}
		}
		for _, half := range []int{1, 2} {
			cand := c.broken(r, c.runs[x], half)
			for _, judged := range []string{"10", "given"} {
				c.measure(cells, x, []string{1: "random", 2: "half random"}[half], "broken", judged, c.runs[x], cand, false, 3, count)
			}
		}
	}
	cells.write(t, "unjudged-given-"+c.name+".tsv", cellHeader+"\tD_turned\tD2_turned\tD3_turned")
}

// TestUnjudgedRule measures what D102 registers, for rule D2 and for D2 with the
// exception for a candidate that lacks three quarters of the known relevant
// documents: every ordered pair of two systems, the exchange of the two, and the
// candidate with random documents for every query, with the serving run's top 10
// judged and with the qrels as they are. It writes
// results/gate-verdicts/unjudged-rule-SET.tsv, whose last columns are the draws
// that fail by rule A and that each of the two turns into "cannot tell":
//
//	RL_UNJUDGED_RULE=../retrieval-lab-data/unjudged/nfcorpus go test -run TestUnjudgedRule -v ./cmd/gate
func TestUnjudgedRule(t *testing.T) {
	dir := os.Getenv("RL_UNJUDGED_RULE")
	if dir == "" {
		t.Skip("set RL_UNJUDGED_RULE to a directory of runs to measure the rates of D102")
	}
	c := readCollection(t, dir)
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	count := func(draw []taken, counts []int) {
		if servingShare(draw) > mostUnjudged || byPlace(draw, false) == fail {
			return
		}
		counts[0]++
		known, lost := 0, 0
		for _, q := range draw {
			known, lost = known+q.known, lost+q.lost
		}
		if 4*lost < 3*known {
			counts[1]++
		}
	}
	r := rand.New(rand.NewPCG(102, 1))
	for _, x := range c.systems {
		cand := c.broken(r, c.runs[x], 1)
		for _, judged := range []string{"10", "given"} {
			for _, y := range c.systems {
				if x != y {
					c.measure(cells, x, y, "", judged, c.runs[x], c.runs[y], false, 2, count)
				}
				if x < y {
					c.measure(cells, x, y, "exchange", judged, c.runs[x], c.runs[y], true, 2, count)
				}
			}
			c.measure(cells, x, "random", "broken", judged, c.runs[x], cand, false, 2, count)
		}
	}
	cells.write(t, "unjudged-rule-"+c.name+".tsv", cellHeader+"\tD2_turned\trule_turned")
}

// TestUnjudgedCase runs the command itself on the case that D100 starts from:
// the serving run's top 10 judged, for each ordered pair of BM25, TF-IDF, LSA and
// their mix on one dataset. It judges the first 300 documents of the report's list
// from the full qrels, then all of them, runs the same command again each time and
// writes the verdicts, beside that of the full qrels, to
// results/gate-verdicts/unjudged-case.tsv. A query for which a system found nothing
// has the line that says so. For each serving run a candidate with random
// documents for every query, and one with them for every other query, stand beside
// these. The last columns are the relevant documents in the serving run's top 10
// that the first verdict's line says the candidate lacks, and all of them:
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
	held := map[string]bool{}
	for _, run := range runs {
		for _, hits := range run {
			for _, h := range hits {
				held[h.DocID] = true
			}
		}
	}
	docs, r := slices.Sorted(maps.Keys(held)), rand.New(rand.NewPCG(100, 2))
	for _, s := range systems {
		for i, qid := range slices.Sorted(maps.Keys(full)) {
			for place, d := range r.Perm(len(docs))[:10] {
				line := fmt.Sprintf("%s Q0 %s %d %d random\n", qid, docs[d], place+1, 10-place)
				if contents[s+" random"] += line; i%2 == 0 {
					contents[s+" half random"] += line
				}
			}
			if i%2 == 1 {
				for place, h := range eval.Ranked(runs[s][qid])[:min(10, len(runs[s][qid]))] {
					contents[s+" half random"] += fmt.Sprintf("%s Q0 %s %d %d t\n", qid, h.DocID, place+1, 10-place)
				}
			}
		}
	}
	f := files(t, contents)
	out := "dataset\tbaseline\tcandidate\tfull\tchange\tlow\thigh\tfirst\tto_judge\tafter_300\tafter_all\tlacks\trelevant\n"
	for _, x := range systems {
		for _, y := range append(slices.Clone(systems), x+" half random", x+" random") {
			if x == y {
				continue
			}
			lacks := "-\t-"
			judge := func(qrels string) report {
				code, rep, summary := gateRun(t, map[string]string{"qrels": files(t, map[string]string{"q": qrels})["q"], "baseline": f[x], "candidate": f[y]})
				lines := strings.Split(strings.TrimSpace(summary), "\n")
				if t.Logf("%s to %s: %s", x, y, lines[len(lines)-1]); code == 1 {
					t.FailNow()
				}
				if m := regexp.MustCompile(` lacks (\d+) of the (\d+) relevant ones `).FindStringSubmatch(summary); m != nil && lacks == "-\t-" {
					lacks = m[1] + "\t" + m[2]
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
			out += fmt.Sprintf("%s\t%s\t%s\t%s\t%+.4f\t%+.4f\t%+.4f\t%s\t%d\t%s\t%s\t%s\n", filepath.Base(dir), x, strings.TrimPrefix(y, x+" "),
				truth.Verdict, truth.Change, truth.Interval[0], truth.Interval[1], first.Verdict, n, cmp.Or(after[300], "-"), cmp.Or(after[n], "-"), lacks)
		}
	}
	if err := os.WriteFile(filepath.Join(verdictResults, "unjudged-case.tsv"), []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestOneSidedRates measures what D136 registers, on the runs of TestUnjudgedRates
// and of scripts/gate-products.py, and writes results/gate-verdicts/onesided-SET.tsv.
// A line has an ordered pair of two systems, the judgements that are known, those of
// the candidate's top 10, of both top 10s or the qrels as they are, and the queries
// of a draw. Then come the draws; those that pass without the rule; of these, those
// where both runs are judged from 80% up; those that the rule turns into "cannot
// tell", and how many of them are judged so; the documents that their lists have
// together; of the turned ones, those that pass and that fail once the list is judged;
// and those that pass with the full qrels, and with both. What was added to D136 once
// these were read comes last, for the turned draws where the candidate's top 10 is
// judged: those that pass when the list is judged 300 documents at a time, as long as
// the gate lists any, and the documents judged on the way; and those that pass with
// 85%, 90% and 95% of the baseline's top 10 judged, documents of the list at random:
//
//	RL_ONE_SIDED=../retrieval-lab-data/unjudged/nfcorpus go test -run TestOneSidedRates -v ./cmd/gate
func TestOneSidedRates(t *testing.T) {
	dir := os.Getenv("RL_ONE_SIDED")
	if dir == "" {
		t.Skip("set RL_ONE_SIDED to a directory of runs to measure the rates of D136")
	}
	c := readCollection(t, dir)
	all := func(q taken) [2]float64 { return q.all }
	// The query as it is at first, with the list judged, and with the full qrels.
	type query struct {
		qid               string
		first, then, full taken
		known             map[string]int
		base, cand        []eval.Hit
		to                []taken // by the place down to which the list is judged
	}
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for _, x := range c.systems {
		for _, y := range c.systems {
			if x == y {
				continue
			}
			sum := c.change(c.runs[x], c.runs[y])
			for _, judged := range []string{"candidate", "both", "given"} {
				var queries []query
				for i, qid := range c.qids {
					full, base, cand := c.full[qid], c.runs[x][i], c.runs[y][i]
					known := full
					if judged != "given" {
						if known = firstJudged(full, cand, 10); known == nil {
							continue
						}
						if judged == "both" {
							maps.Copy(known, firstJudged(full, base, 10))
						}
					}
					then := maps.Clone(known)
					for _, h := range base[:min(10, len(base))] {
						then[h.DocID] = full[h.DocID]
					}
					q := query{qid, take(full, known, base, cand, 0, 1)[0], take(full, then, base, cand, 0, 1)[0], take(full, full, base, cand, 0, 1)[0], known, base, cand, nil}
					if judged == "candidate" {
						q.to = take(full, known, base, cand, 10, 1)
					}
					queries = append(queries, q)
				}
				sizes := []int{50, 100, 300}
				if judged == "given" {
					sizes = []int{25, 50, 100, 300} // as the tables of docs/GATE.md
				}
				for _, n := range sizes {
					key := fmt.Sprintf("%s\t%s\t%s\t%.4f\t%+.4f\t%s\t%d\t%d", c.name, x, y, sum.Baseline, sum.Change, judged, n, cellDraws)
					cells.run(key, func(r *rand.Rand) []int {
						var passed, both, turned, bothTurned, listed, thenPass, thenFail, fullPass, fullThenPass int
						var by300Pass, by300Listed int
						var upTo [3]int
						holes := seed(key) // numbers of its own, so that the draws stay those that were counted first
						for range cellDraws {
							var first, then, full []taken
							var draw []drawn
							var drew []int
							once, zero := map[int]int{}, false
							for range n {
								i := r.IntN(len(queries))
								draw, drew = append(draw, drawn{query: i, to: queries[i].to}), append(drew, i)
								q := queries[i]
								first, then, full = append(first, q.first), append(then, q.then), append(full, q.full)
								once[i] = q.first.unjudgedIn(0)
								zero = zero || q.first.graded0
							}
							if v, _ := verdictOf(first, all); v != pass {
								continue
							}
							passed++
							base, cand := shareOf(first, 0), shareOf(first, 1)
							enough := max(printed(base), printed(cand)) <= printed(mostUnjudged)
							if enough {
								both++
							}
							list := 0
							for _, n := range once {
								list += n
							}
							if !zero || !oneSided(base, cand) || list == 0 {
								continue
							}
							turned, listed = turned+1, listed+list
							if enough {
								bothTurned++
							}
							v, _ := verdictOf(then, all)
							whole, _ := verdictOf(full, all)
							if v == pass {
								thenPass++
							}
							if v == fail {
								thenFail++
							}
							if whole == pass {
								fullPass++
								if v == pass {
									fullThenPass++
								}
							}
							if judged != "candidate" {
								continue
							}
							done, v := inRounds(draw, list)
							by300Listed += done
							if v == pass {
								by300Pass++
							}
							// The list in a random order, judged up to each share, or to its end
							// where the baseline finds nothing for so many queries, which count as unjudged.
							var order [][2]int // a query, and a place in the baseline's top 10
							for _, i := range slices.Sorted(maps.Keys(once)) {
								for place, g := range queries[i].first.gains[0] {
									if g < 0 {
										order = append(order, [2]int{i, place})
									}
								}
							}
							holes.Shuffle(len(order), func(a, b int) { order[a], order[b] = order[b], order[a] })
							times := map[int]int{}
							for _, i := range drew {
								times[i]++
							}
							known := map[int]map[string]int{}
							for j, left := range []float64{0.15, 0.10, 0.05} {
								for ; len(order) > 0 && printed(base) > printed(left); order = order[1:] {
									i, place := order[0][0], order[0][1]
									q := queries[i]
									if known[i] == nil {
										known[i] = maps.Clone(q.known)
									}
									known[i][q.base[place].DocID] = c.full[q.qid][q.base[place].DocID]
									base -= float64(times[i]) / float64(len(q.first.gains[0])) / float64(n)
								}
								part := slices.Clone(first)
								for at, i := range drew {
									if known[i] != nil {
										part[at].all = [2]float64{eval.NDCG(known[i], queries[i].base, 10), eval.NDCG(known[i], queries[i].cand, 10)}
									}
								}
								if v, _ := verdictOf(part, all); v == pass {
									upTo[j]++
								}
							}
						}
						return []int{passed, both, turned, bothTurned, listed, thenPass, thenFail, fullPass, fullThenPass, by300Pass, by300Listed, upTo[0], upTo[1], upTo[2]}
					})
				}
			}
		}
	}
	cells.write(t, "onesided-"+c.name+".tsv", "dataset\tbaseline\tcandidate\tmean\tchange\tjudged\tqueries\t"+strings.Join(oneSidedCounts, "\t"))
}

// oneSidedCounts are the columns of onesided-SET.tsv after the queries of a draw.
var oneSidedCounts = []string{"draws", "passed", "passed_judged", "turned", "turned_judged", "listed", "then_pass", "then_fail", "full_pass", "full_then_pass", "by300_pass", "by300_listed", "pass_at_85", "pass_at_90", "pass_at_95"}

// inRounds judges the list of a draw that the rule turns, of so many documents, 300 at
// a time, and asks the gate each time. It returns how many documents were judged and
// the verdict where the gate passes or fails the candidate or lists none.
func inRounds(draw []drawn, list int) (int, string) {
	for done := 300; ; done += 300 {
		now := judgeList(draw, done)
		v, _ := verdictOf(now, func(q taken) [2]float64 { return q.all })
		base, cand := shareOf(now, 0), shareOf(now, 1)
		lists := oneSided(base, cand)
		if v != pass {
			lists = printed(base) <= printed(mostUnjudged) && (v == cannotTell || byPlace(now, false) != fail)
		}
		if done >= list || !lists {
			return min(done, list), v
		}
	}
}

// TestStatedOneSidedRates holds the table and the counts of D136 and the shares that
// docs/GATE.md and CHANGELOG.md give to results/gate-verdicts, and these to the
// criteria that D136 registers.
func TestStatedOneSidedRates(t *testing.T) {
	sets := [][2]string{{"scifact", "SciFact"}, {"nfcorpus", "NFCorpus"}, {"arguana", "ArguAna"}, {"scidocs", "SCIDOCS"}, {"fiqa", "FiQA"}, {"wands", "WANDS"}}
	// Counts by set, by judgements and by what the line is counted for: the worse
	// candidates, the others, and the number of queries.
	sums := map[string]map[string]int{}
	for _, set := range sets {
		for _, f := range table(t, "onesided-"+set[0]+".tsv") {
			mean, err1 := strconv.ParseFloat(f[3], 64)
			change, err2 := strconv.ParseFloat(f[4], 64)
			if err1 != nil || err2 != nil {
				t.Fatal(err1, err2)
			}
			kind := "right"
			if change <= -0.05*mean {
				kind = "worse"
			}
			for _, key := range []string{set[0] + " " + f[5], set[0] + " " + f[5] + " " + kind, f[5], f[5] + " " + kind, f[5] + " " + f[6], set[0] + " " + f[5] + " " + f[6], set[0] + " " + f[5] + " " + f[1]} {
				if sums[key] == nil {
					sums[key] = map[string]int{}
				}
				for i, name := range oneSidedCounts {
					sums[key][name] += count(t, f[7+i])
				}
			}
		}
	}
	share := func(s map[string]int, n, of string) string {
		return fmt.Sprintf("%.1f%%", 100*float64(s[n])/float64(s[of]))
	}
	row := func(name, prefix string) string {
		w, all := sums[prefix+"candidate worse"], sums[prefix+"candidate"]
		return fmt.Sprintf("| %s | %d, %s | %s, %s | %d, %s |\n", name, w["draws"], share(w, "passed", "draws"), share(w, "then_pass", "turned"), share(w, "then_fail", "turned"), all["full_pass"], share(all, "full_then_pass", "full_pass"))
	}
	added := func(name, prefix string) string {
		w := sums[prefix+"candidate worse"]
		return fmt.Sprintf("| %s | %d | %s | %s | %s | %s | %s |\n", name, w["turned"], share(w, "then_pass", "turned"), share(w, "by300_pass", "turned"), share(w, "pass_at_85", "turned"), share(w, "pass_at_90", "turned"), share(w, "pass_at_95", "turned"))
	}
	worse, all, given := sums["candidate worse"], sums["candidate"], sums["wands given"]
	rounded := func(s map[string]int, n, of string) string {
		return fmt.Sprintf("%.0f%%", 100*float64(s[n])/float64(s[of]))
	}
	wands := func(n string) map[string]int { return sums["wands given "+n] }
	const log, page = "docs/DECISIONS.md", "docs/GATE.md"
	wandsWorse := sums["wands candidate worse"]
	stated := [][2]string{{log, row("all six", "")}, {log, added("all six", "")},
		{log, fmt.Sprintf("On WANDS that is %.0f documents on average for a worse candidate in place of %.0f in rounds.", perDraw(wandsWorse), float64(wandsWorse["by300_listed"])/float64(wandsWorse["turned"]))},
		{page, fmt.Sprintf("In rounds of 300 documents it was %s, and %s on WANDS.", share(worse, "by300_pass", "turned"), rounded(wandsWorse, "by300_pass", "turned"))},
		{page, fmt.Sprintf("90%% of the serving run's, %s of these draws on WANDS still passed a candidate that loses 5%% or more, and %s over the six", rounded(wandsWorse, "pass_at_90", "turned"), rounded(worse, "pass_at_90", "turned"))},
		{"CHANGELOG.md", fmt.Sprintf("in rounds of 300 documents %s passed", share(worse, "by300_pass", "turned"))},
		{log, fmt.Sprintf("none of the %d right passes with both top 10s judged changes, and none of the %d on WANDS", sums["both right"]["passed_judged"], sums["wands given right"]["passed_judged"])},
		{log, fmt.Sprintf("3 holds with %.1f%%, and 4 with %s.", 100-100*float64(worse["then_pass"])/float64(worse["turned"]), share(all, "full_then_pass", "full_pass"))},
		{log, fmt.Sprintf("Of the %d first passes of worse candidates the rule leaves %d, on ArguAna", worse["passed"], sums["arguana candidate worse"]["passed"]-sums["arguana candidate worse"]["turned"])},
		{log, fmt.Sprintf("The list has %.0f documents on average, %.0f with 50 queries, %.0f with 100 and %.0f with 300.", perDraw(all), perDraw(sums["candidate 50"]), perDraw(sums["candidate 100"]), perDraw(sums["candidate 300"]))},
		{log, fmt.Sprintf("it turns %d of %d passes, %s at 25 queries, %s at 50, and %s at 100 and 300. In %d of them the serving run is alltext", given["turned"], given["passed"],
			rounded(wands("25"), "turned", "passed"), rounded(wands("50"), "turned", "passed"), rounded(wands("100"), "turned", "passed"), sums["wands given alltext"]["turned"])},
		{log, fmt.Sprintf("better or lose little: %d is worse by 5%% or more.", sums["wands given worse"]["turned"])},
		{log, fmt.Sprintf("that change nothing, %.0f on average with 100 queries", perDraw(wands("100")))},
		{page, fmt.Sprintf("a candidate that loses 5%% or more passed in %s of the tries when only its own top 10 was judged. Nearly all of these passes are `cannot tell` now, and %s of them pass once the list is judged.", rounded(worse, "passed", "draws"), share(worse, "then_pass", "turned"))},
		{page, fmt.Sprintf("Of the candidates that pass with all judgements of the collection, %s pass again.", rounded(all, "full_then_pass", "full_pass"))},
		{page, fmt.Sprintf("on WANDS with %s to %s of the passes", rounded(wands("300"), "turned", "passed"), rounded(wands("25"), "turned", "passed"))},
		{"CHANGELOG.md", fmt.Sprintf("a candidate that loses 5%% or more passed in %s of the draws", rounded(worse, "passed", "draws"))},
	}
	for _, set := range sets {
		stated = append(stated, [2]string{log, row(set[1], set[0]+" ")}, [2]string{log, added(set[1], set[0]+" ")})
	}
	for _, s := range stated {
		if !strings.Contains(strings.ReplaceAll(string(document(t, s[0])), "\r\n", "\n"), s[1]) {
			t.Errorf("%s does not say %q", s[0], s[1])
		}
	}
	if n := sums["both"]["turned"] + sums["wands given"]["turned_judged"]; n > 0 {
		t.Errorf("criterion 2: %d passes with both runs judged from 80%% up change", n)
	}
	if 20*worse["then_pass"] > worse["turned"] {
		t.Errorf("criterion 3: %d of %d worse candidates pass once the list is judged", worse["then_pass"], worse["turned"])
	}
	if 10*all["full_then_pass"] < 8*all["full_pass"] {
		t.Errorf("criterion 4: %d of %d pass again", all["full_then_pass"], all["full_pass"])
	}
	if sums["scidocs given"]["turned"] > 0 || given["then_pass"] != given["turned"] || rounded(wands("300"), "turned", "passed") != rounded(wands("100"), "turned", "passed") {
		t.Error("the counts with the qrels as they are differ from D136's last point")
	}
}

// perDraw is the mean number of documents on the list of a draw that the rule turns.
func perDraw(s map[string]int) float64 { return float64(s["listed"]) / float64(s["turned"]) }

// TestOneSidedDepths measures the lines c and d that D139 registers, on the runs of
// TestOneSidedRates, and writes results/gate-verdicts/onesided-depths-SET.tsv. A line has
// the measure, an ordered pair of two systems with the serving run's mean and the change
// by the full qrels, the judgements that are known, those of the first documents of the
// candidate or of both runs, or the qrels as they are, and the queries of a draw. Then
// come the draws, those that pass without the rule of D136, with the rule at the depths k
// and 10, as the gate has it, and with the rule at the depths 3 and 5 too. The code of
// 9d24745 counted the lines a and b in onesided20-SET.tsv, and that of b42d491 the lines
// c, d and e without the queries that found nothing, in onesided-answered-SET.tsv and
// onesided-answered10-SET.tsv:
//
//	RL_ONE_SIDED_DEPTHS=../retrieval-lab-data/unjudged/nfcorpus go test -run TestOneSidedDepths -v ./cmd/gate
func TestOneSidedDepths(t *testing.T) {
	dir := os.Getenv("RL_ONE_SIDED_DEPTHS")
	if dir == "" {
		t.Skip("set RL_ONE_SIDED_DEPTHS to a directory of runs to measure the lines of D139")
	}
	c := readCollection(t, dir)
	var opts []options
	for _, k := range []int{10, 20} {
		ndcg, recall := defaults(), defaults()
		ndcg.k = k
		if err := recall.setMetric(fmt.Sprintf("recall@%d", k)); err != nil {
			t.Fatal(err)
		}
		opts = append(opts, ndcg, recall)
	}
	// What is known: the first documents of the candidate alone or of both runs, and 0 for
	// the qrels as they are.
	kinds := []struct {
		name  string
		depth int
		both  bool
	}{{"candidate 3", 3, false}, {"candidate 5", 5, false}, {"both 3", 3, true}, {"both 4", 4, true}, {"both 5", 5, true}, {"both 7", 7, true}, {"both 10", 10, true}, {"both 20", 20, true}, {"given", 0, true}}
	// A query as the gate sees it: the scores of the two runs, their unjudged shares at
	// each depth, whether some grade is 0, and whether both hold the same documents.
	type query struct {
		score      [2]float64
		open       [2][]float64
		zero, same bool
	}
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for _, opt := range opts {
		at := append(judgedTo(opt.k), 5, 3)
		score := func(judged map[string]int, hits []eval.Hit) float64 {
			return opt.score(opt.gains(eval.Qrels{"": judged})[""], hits)
		}
		for _, x := range c.systems {
			for _, y := range c.systems {
				if x == y {
					continue
				}
				mean, change := 0.0, 0.0
				for i, qid := range c.qids {
					b := score(c.full[qid], c.runs[x][i])
					mean, change = mean+b, change+score(c.full[qid], c.runs[y][i])-b
				}
				all := float64(len(c.qids))
				for _, kind := range kinds {
					var queries []query
					for i, qid := range c.qids {
						full, base, cand := c.full[qid], c.runs[x][i], c.runs[y][i]
						known := full
						if kind.depth > 0 {
							if known = firstJudged(full, cand, kind.depth); known == nil {
								continue
							}
							if kind.both {
								maps.Copy(known, firstJudged(full, base, kind.depth))
							}
						}
						q := query{score: [2]float64{score(known, base), score(known, cand)}}
						for _, g := range known {
							q.zero = q.zero || g <= 0
						}
						for r, hits := range [][]eval.Hit{base, cand} {
							for _, depth := range at {
								share := 1.0
								if len(hits) > 0 {
									share = unjudgedShare(known, hits[:min(depth, len(hits))])
								}
								q.open[r] = append(q.open[r], share)
							}
						}
						q.same = sameDocuments(base[:min(opt.k, len(base))], cand[:min(opt.k, len(cand))])
						queries = append(queries, q)
					}
					for _, n := range []int{50, 100, 300} {
						key := fmt.Sprintf("%s\t%s\t%s\t%s\t%.4f\t%+.4f\t%s\t%d\t%d", c.name, opt.measure(), x, y, mean/all, change/all, kind.name, n, cellDraws)
						cells.run(key, func(r *rand.Rand) []int {
							var passed, before, now int
							for range cellDraws {
								pairs, zero, same := make([]pair, n), false, true
								open := [2][]float64{make([]float64, len(at)), make([]float64, len(at))}
								for i := range pairs {
									q := queries[r.IntN(len(queries))]
									pairs[i] = pair{drawIDs[i], q.score[0], q.score[1]}
									zero, same = zero || q.zero, same && q.same
									for side := range open {
										for j := range at {
											open[side][j] += q.open[side][j] / float64(n)
										}
									}
								}
								rep := compare(pairs, nil, nil, nil, nil, opt)
								fact := opt.metric != "" && same && rep.Baseline > 0
								if rep.Verdict != pass && (!fact || rep.Verdict != cannotTell) {
									continue
								}
								passed, before, now = passed+1, before+1, now+1
								first := len(at) // the first place in at of a depth that holds back the pass
								for j := range at {
									if zero && !fact && oneSided(open[0][j], open[1][j]) {
										first = min(first, j)
									}
								}
								if first < len(at) {
									now--
									if at[first] >= 10 { // k, or 10
										before--
									}
								}
							}
							return []int{passed, before, now}
						})
					}
				}
			}
		}
	}
	cells.write(t, "onesided-depths-"+c.name+".tsv", "dataset\tmeasure\tbaseline\tcandidate\tmean\tchange\tjudged\tqueries\tdraws\tpassed\tpassed_before\tpassed_now")
}

// TestStatedOneSidedDepth holds the results of D139 to results/gate-verdicts, and these
// to the two lines that it registers.
func TestStatedOneSidedDepth(t *testing.T) {
	sums := map[string][4]int{} // draws, and the three columns of passes, by set, measure, judgements and worse
	for _, set := range []string{"scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "wands"} {
		for _, f := range table(t, "onesided20-"+set+".tsv") {
			mean, err1 := strconv.ParseFloat(f[4], 64)
			change, err2 := strconv.ParseFloat(f[5], 64)
			if err1 != nil || err2 != nil {
				t.Fatal(err1, err2)
			}
			for _, of := range []string{set, "all"} {
				for _, kind := range []string{"", " worse"} {
					if kind != "" && change > -0.05*mean {
						continue
					}
					key := of + " " + f[1] + " " + f[6] + kind
					sum := sums[key]
					for i := range sum {
						sum[i] += count(t, f[8+i])
					}
					sums[key] = sum
				}
			}
		}
	}
	share := func(n, of int) string { return fmt.Sprintf("%.2f%%", 100*float64(n)/float64(of)) }
	stated := [][2]string{}
	for _, set := range [][2]string{{"scifact", "SciFact"}, {"nfcorpus", "NFCorpus"}, {"arguana", "ArguAna"}, {"scidocs", "SCIDOCS"}, {"fiqa", "FiQA"}, {"wands", "WANDS"}, {"all", "all six"}} {
		row := "| " + set[1] + " |"
		for _, m := range []string{"nDCG@20", "Recall@20"} {
			s := sums[set[0]+" "+m+" candidate 10 worse"]
			row += fmt.Sprintf(" %d, %s, %s |", s[0], share(s[2], s[0]), share(s[3], s[0]))
		}
		stated = append(stated, [2]string{"docs/DECISIONS.md", row + "\n"})
	}
	n, r, w := sums["all nDCG@20 given"], sums["all Recall@20 given"], sums["wands nDCG@20 given"]
	stated = append(stated, [2]string{"docs/DECISIONS.md", fmt.Sprintf("With the qrels as they are %d change by nDCG@20, %s, and %d by Recall@20, %s. All are on WANDS, where the %[1]d are %[5]s of the draws and %.1[6]f%% of the passes",
		n[2]-n[3], share(n[2]-n[3], n[0]), r[2]-r[3], share(r[2]-r[3], r[0]), share(w[2]-w[3], w[0]), 100*float64(w[2]-w[3])/float64(w[2]))})
	worse := sums["all nDCG@20 candidate 10 worse"]
	stated = append(stated, [2]string{"CHANGELOG.md", fmt.Sprintf("passed in %s of the draws so judged, and now in %s", share(worse[2], worse[0]), share(worse[3], worse[0]))})
	for _, s := range stated {
		says(t, s[0], s[1])
	}
	for _, m := range []string{"nDCG@20", "Recall@20"} {
		if s := sums["all "+m+" candidate 10 worse"]; 20*s[3] > s[0] {
			t.Errorf("line a, %s: %d of %d worse candidates pass", m, s[3], s[0])
		}
		for _, judged := range []string{"both 10", "both 20", "given"} {
			s := sums["all "+m+" "+judged]
			if changed := s[2] - s[3]; 100*changed > s[0] || changed > 0 && judged != "given" {
				t.Errorf("line b, %s, %s: %d of %d verdicts change", m, judged, changed, s[0])
			}
		}
	}
}

// TestStatedOneSidedDepths holds the results of the lines c and d of D139 to
// results/gate-verdicts.
func TestStatedOneSidedDepths(t *testing.T) {
	measures := []string{"nDCG@10", "Recall@10", "nDCG@20", "Recall@20"}
	sums := map[string][3]int{} // draws, and the passes before and with the further depths, by measure and judgements
	changed := map[string]int{} // by set, of the first 4 judged by nDCG@10
	for _, set := range []string{"scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "wands"} {
		for _, f := range table(t, "onesided-depths-"+set+".tsv") {
			mean, err1 := strconv.ParseFloat(f[4], 64)
			change, err2 := strconv.ParseFloat(f[5], 64)
			if err1 != nil || err2 != nil {
				t.Fatal(err1, err2)
			}
			if strings.HasPrefix(f[6], "candidate") && change > -0.05*mean {
				continue
			}
			sum := sums[f[1]+" "+f[6]]
			for i, column := range []int{8, 10, 11} {
				sum[i] += count(t, f[column])
			}
			sums[f[1]+" "+f[6]] = sum
			if f[1] == measures[0] && f[6] == "both 4" {
				changed[set] += count(t, f[10]) - count(t, f[11])
				changed["all"] += count(t, f[10]) - count(t, f[11])
			}
		}
	}
	rows := []string{"| the first 4 of both judged |", "| the first 3, 5, 7, 10 or 20 of both, the most |", "| the qrels as they are |"}
	for _, m := range measures {
		for i, kinds := range [][]string{{"both 4"}, {"both 3", "both 5", "both 7", "both 10", "both 20"}, {"given"}} {
			most := 0.0
			for _, kind := range kinds {
				s := sums[m+" "+kind]
				most = max(most, 100*float64(s[1]-s[2])/float64(s[0]))
			}
			rows[i] += fmt.Sprintf(" %.2f%% |", most)
			if missed := most > 1; missed != (i == 0) {
				t.Errorf("line d, %s, %v: %.2f%%", m, kinds, most)
			}
		}
		for _, kind := range []string{"candidate 3", "candidate 5"} {
			if s := sums[m+" "+kind]; 10000*s[2] > s[0] || 100*s[1] < 56*s[0] || 100*s[1] > 76*s[0] {
				t.Errorf("line c, %s, %s: %d and %d of %d worse candidates pass", m, kind, s[1], s[2], s[0])
			}
		}
	}
	const log = "docs/DECISIONS.md"
	for _, row := range rows {
		says(t, log, row+"\n")
	}
	says(t, log, fmt.Sprintf("of the %d verdicts by nDCG@10, %d are on NFCorpus", changed["all"], changed["nfcorpus"]))
}

// TestStatedOneSidedAnswered holds the second count of D139, whose shares leave out the
// queries without a result, to results/gate-verdicts, and with it what docs/GATE.md says
// of a candidate whose first documents alone were judged.
func TestStatedOneSidedAnswered(t *testing.T) {
	worse := func(mean, change string) bool {
		m, err1 := strconv.ParseFloat(mean, 64)
		c, err2 := strconv.ParseFloat(change, 64)
		if err1 != nil || err2 != nil {
			t.Fatal(err1, err2)
		}
		return c <= -0.05*m
	}
	sums := map[string][4]int{} // draws, passes by the rule of 29813f3 and by this one, and verdicts that change
	e := map[string]int{}
	for _, set := range []string{"scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "wands"} {
		for _, f := range table(t, "onesided-answered-"+set+".tsv") {
			if strings.HasPrefix(f[6], "candidate") && !worse(f[4], f[5]) {
				continue
			}
			sum := sums[f[1]+" "+f[6]]
			for i, column := range []int{8, 10, 11, 12} {
				sum[i] += count(t, f[column])
			}
			sums[f[1]+" "+f[6]] = sum
			if set == "nfcorpus" && strings.HasPrefix(f[6], "candidate") && f[11] != "0" {
				t.Errorf("line c, NFCorpus: %v", f)
			}
			if set == "wands" && f[1] == "nDCG@10" && strings.HasPrefix(f[6], "candidate") && f[10] != f[8] {
				t.Errorf("docs/GATE.md has every draw pass on WANDS: %v", f)
			}
		}
		name := "onesided-" + set + ".tsv"
		if set == "nfcorpus" || set == "wands" {
			name = "onesided-answered10-" + set + ".tsv"
		}
		for _, f := range table(t, name) {
			kind := "right "
			if worse(f[3], f[4]) {
				kind = "worse "
			}
			for i, column := range oneSidedCounts {
				for _, key := range []string{"", set + " ", f[1] + " "} {
					e[key+kind+f[5]+" "+column] += count(t, f[7+i])
				}
			}
		}
	}
	most := [2]float64{}
	for key, s := range sums {
		line, n := 1, s[3]
		if strings.Contains(key, "candidate") {
			line, n = 0, s[2]
		}
		most[line] = max(most[line], 100*float64(n)/float64(s[0]))
	}
	share := func(n, of int) float64 { return 100 * float64(n) / float64(of) }
	first := func(depth string) float64 {
		s := sums["nDCG@10 candidate "+depth]
		return share(s[1], s[0])
	}
	turned := func(set string) float64 {
		return 100 - share(e[set+"worse candidate then_pass"], e[set+"worse candidate turned"])
	}
	again := func(set string) float64 {
		return share(e[set+"right candidate full_then_pass"]+e[set+"worse candidate full_then_pass"], e[set+"right candidate full_pass"]+e[set+"worse candidate full_pass"])
	}
	const log = "docs/DECISIONS.md"
	missed, right := e["right given turned_judged"], e["right given passed_judged"]
	says(t, log, fmt.Sprintf("at most %.2f%% pass in each of the eight counts, and none on NFCorpus. Line d is met: in each of the 28 counts at most %.2f%% of the verdicts change", most[0], most[1]))
	says(t, log, fmt.Sprintf("of the %d right passes where both top 10s are judged from 80%% up, %d become `cannot tell`, %.1f%%, where none did. In %d of them the serving run is alltext", right, missed, share(missed, right), e["alltext right given turned_judged"]))
	says(t, log, fmt.Sprintf("%.1f%% do not pass once the list is judged, and of the draws that pass with full judgements %.1f%% pass again. On NFCorpus by itself these are %.1f%% and %.1f%%", turned(""), again(""), turned("nfcorpus "), again("nfcorpus ")))
	says(t, log, fmt.Sprintf("by nDCG@10 in %.2f%% of the draws with the first 3 and in %.2f%% with the first 5", first("3"), first("5")))
	says(t, "docs/GATE.md", fmt.Sprintf("in %.0f%% of such draws with the first 3, and in %.0f%% with the first 5, by nDCG@10 over the six collections, and in all of them on WANDS", first("3"), first("5")))
	four := sums["nDCG@10 both 4"][3] + sums["Recall@10 both 4"][3] + sums["nDCG@20 both 4"][3] + sums["Recall@20 both 4"][3]
	if len(sums) != 8+28 || four != 0 || e["right given then_pass"] != e["right given turned"] {
		t.Errorf("%d counts, %d verdicts change with the first 4 of both judged, and %d of %d pass again", len(sums), four, e["right given then_pass"], e["right given turned"])
	}
}
