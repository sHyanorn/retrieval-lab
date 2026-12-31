package main

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// source is a system of a set of results/gate-recall and the queries of it with
// from least to most relevant documents.
type source struct {
	set, system string
	least, most int
}

// mixSources are the searches whose queries D113 takes as they are, and the pairs of
// which it mixes queries with one relevant document and queries with several: of the
// data that the size was chosen on, which the second reader has read too, and of the
// data that nobody has read.
var mixSources = map[string]struct {
	whole []source
	pairs [][2]source
}{
	"made": {
		[]source{{"nfcorpus", "hybrid", 1, all}, {"nfcorpus", "bm25", 1, all}, {"scidocs", "hybrid", 1, all}, {"fiqa", "hybrid", 1, all}, {"esci", "hybrid", 1, all}, {"nq", "hybrid", 1, all}},
		[][2]source{{{"nq", "hybrid", 1, 1}, {"esci", "hybrid", 6, all}}, {{"fiqa", "hybrid", 1, 1}, {"nfcorpus", "hybrid", 6, all}}, {{"arguana", "bm25", 1, 1}, {"scidocs", "dense", 2, 5}}},
	},
	"held": {
		[]source{{"quora", "bm25", 1, all}, {"dbpedia-entity", "bm25", 1, all}, {"wands", "hybrid", 1, all}, {"wands", "title", 1, all}},
		[][2]source{{{"quora", "bm25", 1, 1}, {"dbpedia-entity", "bm25", 6, all}}, {{"quora", "bm25", 1, 1}, {"wands", "hybrid", 6, all}}, {{"quora", "bm25", 1, 1}, {"quora", "bm25", 2, all}}},
	},
}

const all = math.MaxInt

// mixed is a query by its number of relevant documents and how many of them the
// baseline finds.
type mixed struct{ relevant, found float64 }

func (q mixed) recall() float64 { return q.found / q.relevant }

func readSource(t *testing.T, s source, depth int) []mixed {
	t.Helper()
	rows, at := recallTable(t, s.set+"-queries.tsv")
	var out []mixed
	for _, f := range rows {
		n, err := strconv.Atoi(f[at["relevant"]])
		if err != nil {
			t.Fatal(err)
		}
		if n < s.least || n > s.most {
			continue
		}
		q := mixed{relevant: float64(n)}
		if cell := f[at[s.system]]; cell != "-" {
			if q.found, err = strconv.ParseFloat(strings.Split(cell, "/")[depth], 64); err != nil {
				t.Fatal(err)
			}
		}
		out = append(out, q)
	}
	return out
}

// mixWay is a way in which D113 changes a candidate: some queries of loses lose
// every relevant document, and some of gains find one more, so that these gain the
// share extra of the baseline's Recall and the whole loses one of losses.
type mixWay struct {
	name         string
	lined        bool // the lines of D113 are for it
	losses       []float64
	extra        float64
	loses, gains func(q mixed) bool
}

// mixWays are those that lose by queries with one relevant document, by the others,
// by those that found 80% or more, or by any. In holes, which has no loses, each
// relevant document of any query is gone with the probability of the loss. The last
// two show what the size costs.
var mixWays = func() []mixWay {
	worse := []float64{0.05, 0.06}
	one := func(q mixed) bool { return q.relevant == 1 }
	others := func(q mixed) bool { return !one(q) }
	every := func(mixed) bool { return true }
	return []mixWay{
		{"one", true, worse, 0, one, one},
		{"others", true, worse, 0, others, one},
		{"highest", true, worse, 0, func(q mixed) bool { return q.recall() >= 0.8 }, one},
		{"any", true, worse, 0, every, one},
		{"holes", false, worse, 0, nil, nil},
		{"offset", false, worse, 0.03, one, others},
		{"swap", false, worse, 0.02, one, one},
		{"better", false, []float64{-0.05}, 0.05, every, every},
		{"even", false, []float64{0}, 0.01, every, every},
	}
}()

// singleLine is the highest share of the draws of one candidate that may pass, by
// its loss (D113).
var singleLine = map[float64]float64{0.05: 0.07, 0.06: 0.04}

// decided is how many draws decide where the first 1,000 are above the line.
const decided = 20000

// pools returns the queries of the searches of a set of mixSources, by their names.
// A mix has 20,000 of them.
func pools(t *testing.T, set string, depth int) (names []string, queries map[string][]mixed) {
	t.Helper()
	queries = map[string][]mixed{}
	add := func(name string, pool []mixed) { names, queries[name] = append(names, name), pool }
	for _, s := range mixSources[set].whole {
		add(s.set+"."+s.system+"\t-", readSource(t, s, depth))
	}
	for _, p := range mixSources[set].pairs {
		one, others := readSource(t, p[0], depth), readSource(t, p[1], depth)
		for _, share := range []int{1, 3, 10, 30, 50, 70, 90} {
			var pool []mixed
			for i := range 200 * share {
				pool = append(pool, one[i%len(one)])
			}
			for i := range 200 * (100 - share) {
				pool = append(pool, others[i%len(others)])
			}
			add(fmt.Sprintf("%d%% %s.%s\t%s.%s", share, p[0].set, p[0].system, p[1].set, p[1].system), pool)
		}
	}
	return names, queries
}

// firstPass is the least number of queries at which a candidate that changes no
// Recall passes, on queries spread evenly over the pool. From there on a draw that
// shows none of a loss passes, and the fewer the queries the more such draws.
func firstPass(pool []mixed, opt options) int {
	sorted := slices.SortedFunc(slices.Values(pool), func(a, b mixed) int { return cmp.Compare(a.recall(), b.recall()) })
	return 6 + sort.Search(3000, func(more int) bool {
		scores := make([]float64, 6+more)
		for i := range scores {
			scores[i] = sorted[(2*i+1)*len(sorted)/(2*len(scores))].recall()
		}
		return judgeScores(scores, scores, nil, opt).Verdict == pass
	})
}

// TestRecallMixes counts how often a candidate passes that is 5% or 6% worse, where
// the queries differ in how many relevant documents they have and the loss falls on
// a part of them, and one that is 5% better or as good (D113). It writes results/gate-recall/mixes-SET.tsv: the queries,
// of one search or of two, the depth, the way of mixWays, the loss
// as a share of the baseline's Recall, that Recall, the queries of a draw, 1,000
// draws and those that pass. Where these are more than the line of the loss, 20,000
// further draws and those that pass follow. In these every query gets some other
// document, and the last column has those of the 1,000 that pass where each query
// whose Recall does not change keeps its documents. One of the numbers of queries is
// firstPass. A loss that the queries of its part cannot hold has no line:
//
//	RL_RECALL_MIXES=made go test -run TestRecallMixes -v ./cmd/gate
func TestRecallMixes(t *testing.T) {
	set := os.Getenv("RL_RECALL_MIXES")
	if set == "" {
		t.Skip("set RL_RECALL_MIXES to made or held to measure the rates of D113")
	}
	const draws = 1000
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for depth, k := range recallDepths {
		opt := recallOptions(t, k)
		names, queries := pools(t, set, depth)
		for _, name := range names {
			pool := queries[name]
			recall := meanOf(pool, mixed.recall)
			numbers := []int{50, 100, 150, 300, 1000}
			if n := firstPass(pool, opt); !slices.Contains(numbers, n) {
				numbers = append(numbers, n)
			}
			for _, way := range mixWays {
				for _, loss := range way.losses {
					other, ok := altered(way, loss, pool, k)
					if !ok {
						continue
					}
					for _, n := range numbers {
						cells.run(fmt.Sprintf("%s\t%d\t%s\t%g\t%.4f\t%d", name, k, way.name, loss, recall, n), func(r *rand.Rand) []int {
							count := func(draws int) (passed, kept int) {
								base, cand := make([]float64, n), make([]float64, n)
								for range draws {
									for i := range base {
										q := pool[r.IntN(len(pool))]
										base[i], cand[i] = q.recall(), other(r, q)
									}
									rep := judgeScores(base, cand, nil, opt)
									if rep.Verdict == pass {
										passed++
									}
									if passesKept(rep, base, cand) {
										kept++
									}
								}
								return passed, kept
							}
							passed, kept := count(draws)
							out := []int{draws, passed, 0, 0, kept}
							if way.lined && float64(out[1]) > singleLine[loss]*draws {
								out[2] = decided
								out[3], _ = count(decided)
							}
							return out
						})
					}
				}
			}
		}
	}
	cells.wg.Wait()
	out := "queries_of\tand_of\tk\tway\tloss\tmean\tqueries\tdraws\tpassed\tagain\tagain_passed\tkept_passed\n"
	for _, line := range cells.lines {
		out += *line + "\n"
	}
	writeRecall(t, "mixes-"+set+".tsv", out)
}

// meanOf is the mean of value over the queries.
func meanOf(pool []mixed, value func(q mixed) float64) float64 {
	sum := 0.0
	for _, q := range pool {
		sum += value(q)
	}
	return sum / float64(len(pool))
}

// altered returns the candidate's Recall@k of a query for a way that loses the given
// share of the pool's Recall on average, or false where the queries that change
// cannot hold it.
func altered(way mixWay, loss float64, pool []mixed, k int) (func(r *rand.Rand, q mixed) float64, bool) {
	if way.loses == nil {
		return func(r *rand.Rand, q mixed) float64 {
			left := 0
			for range int(q.found) {
				if r.Float64() >= loss {
					left++
				}
			}
			return float64(left) / q.relevant
		}, true
	}
	lost := func(q mixed) float64 {
		if way.loses(q) {
			return q.recall()
		}
		return 0
	}
	more := func(q mixed) float64 {
		if way.gains(q) && q.found < min(q.relevant, float64(k)) {
			return 1 / q.relevant
		}
		return 0
	}
	recall := meanOf(pool, mixed.recall)
	down, up := (loss+way.extra)*recall/meanOf(pool, lost), 0.0
	if way.extra > 0 {
		up = way.extra * recall / meanOf(pool, more)
	}
	return func(r *rand.Rand, q mixed) float64 {
		switch u := r.Float64(); {
		case u < up:
			return q.recall() + more(q)
		case u >= 1-down:
			return q.recall() - lost(q)
		}
		return q.recall()
	}, up+down <= 1
}

// Each way changes the Recall by the share that its name in the table has.
func TestWaysLoseTheirShare(t *testing.T) {
	r := rand.New(rand.NewPCG(113, 1))
	for _, s := range mixSources["made"].whole {
		pool := readSource(t, s, 0)
		recall := meanOf(pool, mixed.recall)
		for _, way := range mixWays {
			for _, loss := range way.losses {
				other, ok := altered(way, loss, pool, recallDepths[0])
				if !ok {
					continue
				}
				const rounds = 200000
				sum, squares := 0.0, 0.0
				for range rounds {
					q := pool[r.IntN(len(pool))]
					d := (q.recall() - other(r, q)) / recall
					sum, squares = sum+d, squares+d*d
				}
				mean := sum / rounds
				if off := math.Abs(mean - loss); off > 5*math.Sqrt((squares/rounds-mean*mean)/rounds) {
					t.Errorf("%s.%s, %s: a loss of %.4f, want %g", s.set, s.system, way.name, mean, loss)
				}
			}
		}
	}
}

// TestQueriesToJudge counts how often a candidate passes that brings some other
// document to every query and changes no Recall, on the searches of mixSources and on
// FiQA's LSA, with which it passes least often. It writes
// results/gate-recall/enough.tsv: the search, the depth, its Recall, the queries of a
// draw, 10,000 draws and those that pass. The queries are firstPass, a quarter more,
// and 70 divided by the Recall:
//
//	RL_QUERIES_TO_JUDGE=1 go test -run TestQueriesToJudge -v ./cmd/gate
func TestQueriesToJudge(t *testing.T) {
	if os.Getenv("RL_QUERIES_TO_JUDGE") == "" {
		t.Skip("set RL_QUERIES_TO_JUDGE to count how many queries a pass takes")
	}
	const draws = 10000
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for _, s := range slices.Concat(mixSources["made"].whole, mixSources["held"].whole, []source{{"fiqa", "lsa", 1, all}}) {
		for depth, k := range recallDepths {
			opt, pool := recallOptions(t, k), readSource(t, s, depth)
			recall, first := meanOf(pool, mixed.recall), firstPass(pool, opt)
			for _, n := range []int{first, first + (first+3)/4, int(math.Ceil(70 / recall))} {
				cells.run(fmt.Sprintf("%s.%s\t%d\t%.4f\t%d\t%d", s.set, s.system, k, recall, n, draws), func(r *rand.Rand) []int {
					passed, scores := 0, make([]float64, n)
					for range draws {
						for i := range scores {
							scores[i] = pool[r.IntN(len(pool))].recall()
						}
						if judgeScores(scores, scores, nil, opt).Verdict == pass {
							passed++
						}
					}
					return []int{passed}
				})
			}
		}
	}
	cells.wg.Wait()
	out := "search\tk\trecall\tqueries\tdraws\tpassed\n"
	for _, line := range cells.lines {
		out += *line + "\n"
	}
	writeRecall(t, "enough.tsv", out)
}

// docs/GATE.md says how many queries to judge by the counts of TestQueriesToJudge.
func TestStatedQueriesToJudge(t *testing.T) {
	rows, _ := recallTable(t, "enough.tsv")
	least := [3]float64{1, 1, 1} // of firstPass, a quarter more, and 70 divided by the Recall
	for i, f := range rows {
		passed, err := strconv.ParseFloat(f[5], 64)
		if err != nil {
			t.Fatal(err)
		}
		least[i%3] = min(least[i%3], passed/10000)
	}
	says(t, "docs/GATE.md", fmt.Sprintf("changes no Recall then passes in about %s of the tries or more", share(least[2], 1)))
	says(t, "docs/GATE.md", fmt.Sprintf("changes no Recall passes in about %s of the tries or more, and with a quarter more in about %s:", share(least[0], 1), share(least[1], 1)))
	says(t, "docs/DECISIONS.md", fmt.Sprintf("At that number about %s of the draws pass or more, with a quarter more about %s, and with 70 divided by the Recall about %s", share(least[0], 1), share(least[1], 1), share(least[2], 1)))
}

// oneRelevantPeak is the highest chance, over the numbers of queries, that a
// candidate passes that only loses, by the given share of a Recall, where every
// query has one relevant document. The number of the lost queries is binomial.
func oneRelevantPeak(t *testing.T, recall, loss float64) (chance float64, queries int) {
	t.Helper()
	opt := recallOptions(t, 10)
	for n := int(40 / recall); n <= int(120/recall); n++ {
		found := int(math.Round(recall * float64(n)))
		base := append(repeated(1, found), make([]float64, n-found)...)
		cand, p := slices.Clone(base), loss*float64(found)/float64(n)
		passes, term := 0.0, math.Pow(1-p, float64(n))
		for lost := 0; judgeScores(base, cand, nil, opt).Verdict == pass; lost++ {
			passes += term
			term *= p / (1 - p) * float64(n-lost) / float64(lost+1)
			cand[lost] = 0
		}
		if passes > chance {
			chance, queries = passes, n
		}
	}
	return chance, queries
}

// The lines of D113 are what a candidate reaches where every query has one relevant
// document, for which the rule is to stay as it is, and three standard errors of the
// draws that decide, as a whole percent.
func TestLinesOfOneCandidate(t *testing.T) {
	var peaks []string
	for _, loss := range []float64{0.05, 0.06} {
		most := 0.0
		for _, recall := range []float64{0.3, 0.5, 0.7, 0.9, 1} {
			chance, n := oneRelevantPeak(t, recall, loss)
			t.Logf("loss %g, Recall %g: %.4f at %d queries", loss, recall, chance, n)
			most = max(most, chance)
		}
		if line := math.Round(100*(most+3*math.Sqrt(most*(1-most)/decided))) / 100; line != singleLine[loss] {
			t.Errorf("the line for a loss of %g is %g, and the highest chance %g makes it %g", loss, singleLine[loss], most, line)
		}
		peaks = append(peaks, share(most, 1))
	}
	says(t, "docs/DECISIONS.md", fmt.Sprintf("its highest value is %s for T = 5%% and %s for T = 6%% (`TestLinesOfOneCandidate`)", peaks[0], peaks[1]))
	says(t, "docs/GATE.md", fmt.Sprintf("one that loses just the accepted 5%% passes in %s of the tries at the worst number of queries, about 1 in 15, and one that loses 6%% in %s", peaks[0], peaks[1]))
}

// mixCase is a line of TestRecallMixes, with the share of its draws that pass: of
// those that decide, where the first are above the line, and of the first where the
// queries keep their documents.
type mixCase struct {
	name, k, way, loss, queries string
	mean, passed, kept          float64
}

func readMixes(t *testing.T, set string) []mixCase {
	t.Helper()
	rows, at := recallTable(t, "mixes-"+set+".tsv")
	var out []mixCase
	for _, f := range rows {
		var n [5]float64
		for i := range n {
			var err error
			if n[i], err = strconv.ParseFloat(f[at["draws"]+i], 64); err != nil {
				t.Fatal(err)
			}
		}
		c := mixCase{f[at["queries_of"]] + "\t" + f[at["and_of"]], f[at["k"]], f[at["way"]], f[at["loss"]], f[at["queries"]], 0, n[1] / n[0], n[4] / n[0]}
		if n[2] > 0 {
			c.passed = n[3] / n[2]
		}
		var err error
		if c.mean, err = strconv.ParseFloat(f[at["mean"]], 64); err != nil {
			t.Fatal(err)
		}
		out = append(out, c)
	}
	return out
}

// The mix on which D113 misses its line: how much of all that is found its queries
// with one relevant document hold, and how many draws hold none that was answered.
func TestStatedMissedMix(t *testing.T) {
	_, queries := pools(t, "held", 0)
	pool := queries["1% quora.bm25\tdbpedia-entity.bm25"]
	of := meanOf(pool, func(q mixed) float64 {
		if q.relevant == 1 {
			return q.recall()
		}
		return 0
	})
	none := share(math.Pow(1-of, 300), 1) // a query with one that was answered has the Recall 1
	says(t, "docs/DECISIONS.md", fmt.Sprintf("those few hold %.0f%% of all that is found at k 10, and the candidate loses nearly each of them. Of the draws of 300 queries %s hold none that was answered", 100*of/meanOf(pool, mixed.recall), none))
	for _, c := range readMixes(t, "held") {
		if c.name == "1% quora.bm25\tdbpedia-entity.bm25" && c.k == "10" && c.way == "one" && c.loss == "0.06" && c.queries == "300" {
			says(t, "docs/GATE.md", fmt.Sprintf("passes in %s of the tries of 300 queries, since %s of them hold none", share(c.passed, 1), none))
		}
	}
}

// TestStatedRecallMixes holds the result of D113 to its counts, and those of the
// data for its lines to the lines.
func TestStatedRecallMixes(t *testing.T) {
	const log = "docs/DECISIONS.md"
	lined := map[string]bool{}
	for _, way := range mixWays {
		lined[way.name] = way.lined
	}
	from := map[string]string{} // the Recall of a search, and the queries from which on no change passes
	for set := range mixSources {
		cases := readMixes(t, set)
		var said []any
		for _, loss := range []float64{0.05, 0.06} {
			n, over, most := 0, 0, 0.0
			for _, c := range cases {
				if lined[c.way] && c.loss == fmt.Sprint(loss) {
					n, most = n+1, max(most, c.passed)
					if c.passed > singleLine[loss] {
						over++
					}
				}
			}
			if set == "held" {
				meets(t, fmt.Sprintf("D113, a loss of %g", loss), over == 0)
			}
			said = append(said, over, n, share(most, 1))
		}
		says(t, log, map[string]string{"made": "On the data for the choice", "held": "On the data for the lines"}[set]+
			fmt.Sprintf(" %d of the %d cases with a loss of 5%% are above the line, the highest with %s, and %d of the %d with a loss of 6%%, the highest with %s", said...))
		// The same with the rule on the same documents, by the queries of a draw.
		name := map[string]string{"made": "for the choice", "held": "for the lines"}[set]
		said = nil
		for _, loss := range []float64{0.05, 0.06} {
			row, all := fmt.Sprintf("  | %s, a loss of %g%% |", name, 100*loss), [2]int{}
			highest := 0.0
			for _, queries := range []string{"50", "100", "150", "300", "1000", ""} {
				over, n, most := 0, 0, 0.0
				for _, c := range cases {
					if lined[c.way] && c.loss == fmt.Sprint(loss) && (queries == "" || c.queries == queries) {
						n, most = n+1, max(most, c.kept)
						if c.kept > singleLine[loss] {
							over++
						}
					}
				}
				if queries == "" {
					all, highest = [2]int{over, n}, most
				} else {
					row += fmt.Sprintf(" %d of %d, %s |", over, n, share(most, 1))
				}
			}
			says(t, log, row+"\n")
			said = append(said, all[0], all[1], share(highest, 1))
		}
		says(t, log, fmt.Sprintf(name+" %d of the %d cases with a loss of 5%% are then above the line, the highest with %s, and %d of the %d with a loss of 6%%, the highest with %s", said...))
		if set == "made" {
			most := 0.0
			for _, c := range cases {
				if !lined[c.way] && slices.Contains([]string{"0.05", "0.06"}, c.loss) {
					most = max(most, c.passed)
				}
			}
			says(t, log, fmt.Sprintf("The ways without a line pass in up to %s of the draws", share(most, 1)))
		}
		// What the size costs, on the searches as they are. The second number of a
		// cell is of the rule taken, and the first is of the one before.
		for _, s := range mixSources[set].whole {
			for _, k := range []string{"10", "20"} {
				passed, first, mean := map[string]string{}, "", 0.0
				for _, c := range cases {
					if c.name != s.set+"."+s.system+"\t-" || c.k != k {
						continue
					}
					passed[c.way+c.queries], mean = share(c.passed, 1), c.mean
					if !slices.Contains([]string{"50", "100", "150", "300", "1000"}, c.queries) {
						first = c.queries
					}
				}
				before := `([^ ,|]+, )?`
				if set == "made" {
					before = `[^ ,|]+, `
				}
				row := fmt.Sprintf(`\| %s\.%s, %s \| %.2f \|`, s.set, s.system, k, mean)
				for _, now := range []string{first, passed["even100"], passed["even300"], passed["better100"], passed["better300"]} {
					row += " " + before + regexp.QuoteMeta(now) + ` \|`
				}
				if !regexp.MustCompile(row).Match(document(t, log)) {
					t.Errorf("%s has no line %s", log, row)
				}
				from[s.set+"."+s.system+k] = fmt.Sprintf("%.2f, %s", mean, first)
			}
		}
	}
	for _, k := range []string{"10", "20"} {
		row := "| " + k
		for _, s := range []string{"nq.hybrid", "fiqa.hybrid", "esci.hybrid", "dbpedia-entity.bm25", "nfcorpus.hybrid", "wands.hybrid"} {
			row += " | " + from[s+k]
		}
		says(t, "docs/GATE.md", row+" |\n")
	}
}
