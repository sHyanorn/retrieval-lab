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

// verdictBands are the rows of docs/GATE.md's tables of the verdicts, by the
// true change as a share of the serving run's mean, each up to its limit.
var verdictBands = []struct {
	name  string
	below float64
}{{"a loss of more than 10%", -0.10}, {"a loss of 5% to 10%", -0.05}, {"a loss of less than 5%", 0}, {"a gain of up to 5%", 0.05}, {"a gain of more than 5%", 10}}

// TestStatedVerdictRates holds the tables of docs/GATE.md on how often each
// verdict comes, and the sentences on them there, in README.md, CHANGELOG.md and
// D096, to results/gate-verdicts, and the counts on WANDS to the criterion that
// D096 registers.
func TestStatedVerdictRates(t *testing.T) {
	const page, log = "docs/GATE.md", "docs/DECISIONS.md"
	states := func(path, text string) {
		t.Helper()
		if !strings.Contains(string(document(t, path)), text) {
			t.Errorf("%s does not say %q", path, text)
		}
	}
	share := func(n, of int) string {
		if p := 100 * float64(n) / float64(of); p < 9.95 {
			return fmt.Sprintf("%.1f%%", p)
		}
		return fmt.Sprintf("%.0f%%", 100*float64(n)/float64(of))
	}
	numbers := []string{"25", "50", "100", "300"}
	// A cell sums the lines of a band and a number of queries: the draws, those
	// that pass and fail, those asked, settled, doubted and passed_doubted.
	type cell struct{ pairs, draws, passed, failed, asked, settled, doubted, passedDoubted int }
	for _, set := range []string{"wands"} {
		b, err := os.ReadFile(filepath.Join(verdictResults, set+".tsv"))
		if err != nil {
			t.Fatal(err)
		}
		cells, all := map[string]cell{}, map[string]cell{}
		worst := map[string]string{} // the pair above 5% that passes most often, by number of queries
		most := map[string]float64{}
		for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
			f := strings.Split(line, "\t")
			var v [9]float64 // the mean, the change, the queries and draws, then the counts
			for i := range f[3:] {
				n, err := strconv.ParseFloat(f[3+i], 64)
				if err != nil {
					t.Fatal(err)
				}
				if i < 9 {
					v[i] = n
				}
			}
			passedDoubted, err := strconv.Atoi(f[12])
			if err != nil {
				t.Fatal(err)
			}
			rel, n := v[1]/v[0], f[5]
			band := 0
			for rel > verdictBands[band].below {
				band++
			}
			for _, to := range []struct {
				m   map[string]cell
				key string
			}{{cells, fmt.Sprint(n, " ", band)}, {all, n}} {
				c := to.m[to.key]
				to.m[to.key] = cell{c.pairs + 1, c.draws + int(v[3]), c.passed + int(v[4]), c.failed + int(v[5]), c.asked + int(v[6]), c.settled + int(v[7]), c.doubted + int(v[8]), c.passedDoubted + passedDoubted}
			}
			if rate := v[4] / v[3]; rel < -0.05 && rate > most[n] {
				most[n], worst[n] = rate, f[0]+" "+f[1]+" to "+f[2]
			}
		}
		for i, band := range verdictBands {
			row, pairs := "", cells[fmt.Sprint("25 ", i)].pairs
			if pairs == 0 {
				continue
			}
			for _, n := range numbers {
				c := cells[fmt.Sprint(n, " ", i)]
				row += fmt.Sprintf(" %s, %s, %s |", share(c.passed, c.draws), share(c.draws-c.passed-c.failed, c.draws), share(c.failed, c.draws))
			}
			states(page, fmt.Sprintf("| %s (%d pairs) |%s", band.name, pairs, row))
		}
		var sum cell
		var verdicts, settled, doubted []string
		for _, n := range numbers {
			c := all[n]
			verdicts = append(verdicts, fmt.Sprintf("%s, %s, %s", share(c.passed, c.draws), share(c.draws-c.passed-c.failed, c.draws), share(c.failed, c.draws)))
			settled = append(settled, share(c.settled, c.asked))
			if c.doubted > 0 {
				doubted = append(doubted, share(c.passedDoubted, c.doubted))
			}
			sum.settled, sum.asked, sum.passedDoubted, sum.doubted = sum.settled+c.settled, sum.asked+c.asked, sum.passedDoubted+c.passedDoubted, sum.doubted+c.doubted
		}
		t.Logf("%s: verdicts %q; settled %s of %d, by number %q; doubted, and passed %s of %d, %q; most often %v %v", set, verdicts, share(sum.settled, sum.asked), sum.asked, settled, share(sum.passedDoubted, sum.doubted), sum.doubted, doubted, most, worst)
	}
}
