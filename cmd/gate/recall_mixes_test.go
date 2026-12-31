package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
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

// mixSources are the queries with one relevant document and the others that D113
// mixes, from the data that the rule was made on and from the held-out data.
var mixSources = map[string]struct{ one, others []source }{
	"made": {
		[]source{{"fiqa", "hybrid", 1, 1}, {"arguana", "bm25", 1, 1}},
		[]source{{"nfcorpus", "hybrid", 6, math.MaxInt}, {"scidocs", "dense", 2, 5}, {"fiqa", "bm25", 2, math.MaxInt}},
	},
	"held": {
		[]source{{"nq", "hybrid", 1, 1}, {"nq", "multifield", 1, 1}, {"esci", "hybrid", 1, 1}},
		[]source{{"nq", "hybrid.gte-k20", 2, 5}, {"esci", "title", 6, math.MaxInt}, {"esci", "dense", 2, 5}, {"wands", "hybrid", 6, math.MaxInt}},
	},
}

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

// mixLosses are the ways in which D113 makes a candidate worse. Each returns the
// Recall that is lost from, or gained by, a query of the mix with probability 1, by
// the probabilities that make its mean what the way asks for.
//
//   - one, others, even: queries with one relevant document, the others, or all lose
//     every relevant document
//
// The ways after them are outside of the lines:
//
//   - holes: each relevant document of every query is gone
//   - highest: queries that find half or more of their documents lose all
//   - offset: queries with one lose 3% more than the others gain
//   - swap: queries with one lose 2% more, and others with one that found nothing
//     find it
var mixLosses = []string{"one", "others", "even", "holes", "highest", "offset", "swap"}

// TestRecallMixes counts how often a candidate passes that is 5% or 6% worse,
// where queries with one relevant document and with several are mixed and the loss
// falls on a part of them (D113). It writes results/gate-recall/mixes-SET.tsv: the
// two sources of the queries, the depth, the share of the queries with one relevant
// document, the way in which the candidate loses, the loss as a share of the
// baseline's Recall, that Recall, the queries of a draw, the draws and those that
// pass. A loss that the queries of its part cannot hold has no line:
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
		for _, x := range mixSources[set].one {
			for _, y := range mixSources[set].others {
				one, others := readSource(t, x, depth), readSource(t, y, depth)
				for _, of := range []float64{0.1, 0.3, 0.5, 0.7, 0.9} {
					// mean is the mean of value over the mix.
					mean := func(value func(q mixed) float64) float64 {
						a, b := 0.0, 0.0
						for _, q := range one {
							a += value(q) / float64(len(one))
						}
						for _, q := range others {
							b += value(q) / float64(len(others))
						}
						return float64(of*a) + float64((1-of)*b)
					}
					recall := mean(mixed.recall)
					for _, way := range mixLosses {
						for _, loss := range []float64{0.05, 0.06} {
							worse, ok := worsened(way, float64(loss*recall), recall, mean)
							if !ok {
								continue
							}
							for _, n := range []int{50, 100, 150, 300, 1000} {
								key := fmt.Sprintf("%s.%s\t%s.%s\t%d\t%g\t%s\t%g\t%.4f\t%d\t%d", x.set, x.system, y.set, y.system, k, of, way, loss, recall, n, draws)
								cells.run(key, func(r *rand.Rand) []int {
									passed := 0
									base, cand := make([]float64, n), make([]float64, n)
									for range draws {
										for i := range base {
											q := others[r.IntN(len(others))]
											if r.Float64() < of {
												q = one[r.IntN(len(one))]
											}
											base[i], cand[i] = q.recall(), worse(r, q)
										}
										if judgeScores(base, cand, nil, opt).Verdict == pass {
											passed++
										}
									}
									return []int{passed}
								})
							}
						}
					}
				}
			}
		}
	}
	cells.wg.Wait()
	out := "one\tothers\tk\tshare\tway\tloss\tmean\tqueries\tdraws\tpassed\n"
	for _, line := range cells.lines {
		out += *line + "\n"
	}
	writeRecall(t, "mixes-"+set+".tsv", out)
}

// worsened returns the candidate's Recall of a query for a way of mixLosses that
// loses the given Recall on average, where the baseline's is recall and mean gives
// means over the mix. It returns false where the queries cannot hold the loss.
func worsened(way string, loss, recall float64, mean func(func(q mixed) float64) float64) (func(r *rand.Rand, q mixed) float64, bool) {
	// chance is the probability at which queries that change by value change the
	// mean by change.
	chance := func(change float64, value func(q mixed) float64) float64 {
		if all := mean(value); all > 0 {
			return change / all
		}
		return math.Inf(1)
	}
	// among is a query's Recall where in holds, and else 0.
	among := func(in func(q mixed) bool) func(q mixed) float64 {
		return func(q mixed) float64 {
			if in(q) {
				return q.recall()
			}
			return 0
		}
	}
	single := func(q mixed) bool { return q.relevant == 1 }
	// all loses every document of the queries of in.
	all := func(change float64, in func(q mixed) bool) (func(r *rand.Rand, q mixed) float64, float64) {
		p := chance(change, among(in))
		return func(r *rand.Rand, q mixed) float64 {
			if in(q) && r.Float64() < p {
				return 0
			}
			return q.recall()
		}, p
	}
	// more is what a query gains by one more document, where in holds.
	more := func(in func(q mixed) bool) func(q mixed) float64 {
		return func(q mixed) float64 {
			if in(q) && q.found < q.relevant {
				return 1 / q.relevant
			}
			return 0
		}
	}
	var lose func(r *rand.Rand, q mixed) float64
	var p float64
	switch way {
	case "one":
		lose, p = all(loss, single)
	case "others":
		lose, p = all(loss, func(q mixed) bool { return !single(q) })
	case "even":
		lose, p = all(loss, func(mixed) bool { return true })
	case "highest":
		lose, p = all(loss, func(q mixed) bool { return q.recall() >= 0.5 })
	case "holes":
		p = loss / recall
		return func(r *rand.Rand, q mixed) float64 {
			left := 0
			for range int(q.found) {
				if r.Float64() >= p {
					left++
				}
			}
			return float64(left) / q.relevant
		}, true
	case "offset", "swap":
		extra, gains := 0.03, func(q mixed) bool { return !single(q) }
		if way == "swap" {
			extra, gains = 0.02, single
		}
		gain := more(gains)
		lose, p = all(loss+float64(extra*recall), single)
		up := chance(float64(extra*recall), gain)
		return func(r *rand.Rand, q mixed) float64 {
			if gain(q) > 0 && r.Float64() < up {
				return q.recall() + gain(q)
			}
			return lose(r, q)
		}, p <= 1 && up <= 1
	}
	return lose, p <= 1
}

// mixPasses are the shares of the draws that pass by the way in which the candidate
// loses, the loss and the number of queries, over all mixes and, for "" as the
// number, over all numbers too; and the highest share of a single mix by the loss,
// among the ways that have a line.
func mixPasses(t *testing.T, set string) (shares map[[3]string]float64, most map[string]float64) {
	t.Helper()
	rows, at := recallTable(t, "mixes-"+set+".tsv")
	draws, passed := map[[3]string]float64{}, map[[3]string]float64{}
	most = map[string]float64{}
	for _, f := range rows {
		n, err := strconv.ParseFloat(f[at["draws"]], 64)
		if err != nil {
			t.Fatal(err)
		}
		p, err := strconv.ParseFloat(f[at["passed"]], 64)
		if err != nil {
			t.Fatal(err)
		}
		way, loss := f[at["way"]], f[at["loss"]]
		for _, queries := range []string{f[at["queries"]], ""} {
			key := [3]string{way, loss, queries}
			draws[key], passed[key] = draws[key]+n, passed[key]+p
		}
		if slices.Contains(mixLosses[:3], way) {
			most[loss] = max(most[loss], p/n)
		}
	}
	shares = map[[3]string]float64{}
	for key := range draws {
		shares[key] = passed[key] / draws[key]
	}
	return shares, most
}

// mixTable is the table of D113 on the counts of a set.
func mixTable(t *testing.T, set string) string {
	t.Helper()
	shares, _ := mixPasses(t, set)
	var out strings.Builder
	for _, way := range mixLosses {
		for _, loss := range []string{"0.05", "0.06"} {
			fmt.Fprintf(&out, "  | %s | %s |", way, map[string]string{"0.05": "5%", "0.06": "6%"}[loss])
			for _, n := range []string{"50", "100", "150", "300", "1000", ""} {
				fmt.Fprintf(&out, " %s |", share(shares[[3]string{way, loss, n}], 1))
			}
			out.WriteString("\n")
		}
	}
	return out.String()
}

// TestStatedRecallMixes holds the tables of D113 to the counts.
func TestStatedRecallMixes(t *testing.T) {
	if _, err := os.Stat(filepath.Join(recallResults, "mixes-made.tsv")); err != nil {
		t.Skip("D113 is not measured yet")
	}
	says(t, "docs/DECISIONS.md", mixTable(t, "made"))
}
