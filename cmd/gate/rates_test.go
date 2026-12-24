package main

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

var verdictResults = filepath.Join("..", "..", "results", "gate-verdicts")

// TestVerdictRates measures what D096 registers, on WANDS and on the six
// datasets of D093, and writes it to results/gate-verdicts: for each ordered
// pair of two systems and each number of queries, how many draws pass and how
// many fail. Of the first 200 draws that end with "cannot tell", those whose
// line asks for a number of queries count as asked, and as settled when the
// verdict is another once as many are drawn on top. Those whose line says that
// more queries would probably not pass the candidate count as doubted, and as
// passed_doubted when it does pass with the number that the same formula gives.
// WANDS' scores are results/gate-verdicts/wands-queries.tsv, which
// scripts/gate-wands.py makes:
//
//	RL_VERDICT_RATES=wands go test -run TestVerdictRates -v ./cmd/gate
//	RL_VERDICT_RATES=own go test -run TestVerdictRates -v ./cmd/gate
func TestVerdictRates(t *testing.T) {
	set := os.Getenv("RL_VERDICT_RATES")
	var data []*groupData
	draws := 1000
	switch set {
	case "":
		t.Skip("set RL_VERDICT_RATES to wands or own to measure the rates of D096")
	case "wands":
		data, draws = []*groupData{readWANDS(t)}, 2000
	case "own":
		data = readGroupData(t)
	default:
		t.Fatalf("RL_VERDICT_RATES is %q, want wands or own", set)
	}
	const extended, most = 200, 20000
	ids := make([]string, most)
	for i := range ids {
		ids[i] = fmt.Sprintf("%05d", i)
	}
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for _, d := range data {
		all := len(d.scores[d.systems[0]])
		if all < 300 {
			continue
		}
		for _, x := range d.systems {
			for _, y := range d.systems {
				if x == y {
					continue
				}
				a, b := d.scores[x], d.scores[y]
				mean, change := 0.0, 0.0
				for q := range a {
					mean += a[q] / float64(all)
					change += (b[q] - a[q]) / float64(all)
				}
				for _, n := range []int{25, 50, 100, 300} {
					cells.run(fmt.Sprintf("%s\t%s\t%s\t%.6f\t%+.6f\t%d\t%d", d.name, x, y, mean, change, n, draws), func(r *rand.Rand) []int {
						// draw appends queries to pairs up to n.
						draw := func(pairs []pair, n int) []pair {
							for len(pairs) < n {
								q := r.IntN(all)
								pairs = append(pairs, pair{ids[len(pairs)], a[q], b[q]})
							}
							return pairs
						}
						var passed, failed, asked, settled, doubted, passedDoubted int
						for range draws {
							pairs := draw(nil, n)
							rep := compare(pairs, nil, nil, nil, nil, defaults())
							switch {
							case rep.Verdict == pass:
								passed++
							case rep.Verdict == fail:
								failed++
							case asked+doubted < extended:
								more := rep.summary.moreQueries(rep.MaxLoss, 0)
								then := compare(draw(pairs, min(n+more, most)), nil, nil, nil, nil, defaults()).Verdict
								if rep.MoreQueries > 0 {
									asked++
									if then != cannotTell {
										settled++
									}
								} else {
									doubted++
									if then == pass {
										passedDoubted++
									}
								}
							}
						}
						return []int{passed, failed, asked, settled, doubted, passedDoubted}
					})
				}
			}
		}
	}
	cells.write(t, filepath.Join(verdictResults, set+".tsv"), "dataset\tbaseline\tcandidate\tmean\tchange\tqueries\tdraws\tpassed\tfailed\tasked\tsettled\tdoubted\tpassed_doubted")
}

// readWANDS reads the nDCG@10 of each query of WANDS for the six systems of
// D096.
func readWANDS(t *testing.T) *groupData {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(verdictResults, "wands-queries.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")
	d := &groupData{name: "wands", systems: strings.Split(lines[0], "\t")[1:], scores: map[string][]float64{}}
	for _, line := range lines[1:] {
		f := strings.Split(line, "\t")
		d.qids = append(d.qids, f[0])
		for i, s := range d.systems {
			v, err := strconv.ParseFloat(f[i+1], 64)
			if err != nil {
				t.Fatal(err)
			}
			d.scores[s] = append(d.scores[s], v)
		}
	}
	return d
}
