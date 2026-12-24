package main

import (
	"fmt"
	"math"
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
								more := rep.moreQueries(rep.MaxLoss, 0)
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
}{{"a loss of more than 10%", -0.10}, {"a loss of 5% to 10%", -0.05}, {"a loss of less than 5%", 0}, {"a gain of up to 5%", 0.05}, {"a gain of more than 5%", math.Inf(1)}}

// TestStatedVerdictRates holds the tables of docs/GATE.md on how often each
// verdict comes, and the sentences on them there, in README.md, CHANGELOG.md and
// docs/DECISIONS.md, to results/gate-verdicts, and WANDS' counts to the criterion
// that D096 registers.
func TestStatedVerdictRates(t *testing.T) {
	const page, log = "docs/GATE.md", "docs/DECISIONS.md"
	states := func(path, text string) {
		t.Helper()
		if !strings.Contains(string(document(t, path)), text) {
			t.Errorf("%s does not say %q", path, text)
		}
	}
	percent := func(n, of float64) string {
		if p := 100 * n / of; p < 9.95 {
			return fmt.Sprintf("%.1f%%", p)
		}
		return fmt.Sprintf("%.0f%%", 100*n/of)
	}
	// The columns of a file that are counts, summed over some of its lines.
	const draws, passed, failed, asked, settled, doubted, passedDoubted = 0, 1, 2, 3, 4, 5, 6
	type counts struct {
		n     [7]float64
		pairs int
	}
	numbers := []string{"25", "50", "100", "300"}
	read := func(set string) (cells map[string]*counts, most map[string]float64) {
		b, err := os.ReadFile(filepath.Join(verdictResults, set+".tsv"))
		if err != nil {
			t.Fatal(err)
		}
		cells, most = map[string]*counts{}, map[string]float64{}
		for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
			f := strings.Split(line, "\t")
			var v [10]float64 // the mean, the change, the queries and the counts
			for i := range v {
				if v[i], err = strconv.ParseFloat(f[3+i], 64); err != nil {
					t.Fatal(err)
				}
			}
			change, n, band := v[1]/v[0], f[5], 0
			for change > verdictBands[band].below {
				band++
			}
			keys := []string{n, n + " " + verdictBands[band].name, "all"}
			if change < -0.05 {
				keys, most[n] = append(keys, n+" above the accepted loss"), max(most[n], v[3+passed]/v[3])
			}
			for _, key := range keys {
				c := cells[key]
				if c == nil {
					c = &counts{}
					cells[key] = c
				}
				c.pairs++
				for i := range c.n {
					c.n[i] += v[3+i]
				}
			}
		}
		return cells, most
	}
	tables := map[string]map[string]*counts{}
	most := map[string]map[string]float64{}
	for _, set := range []string{"wands", "own"} {
		cells, highest := read(set)
		tables[set], most[set] = cells, highest
		for _, band := range verdictBands {
			row := ""
			for _, n := range numbers {
				c := cells[n+" "+band.name]
				if c == nil {
					continue
				}
				row += fmt.Sprintf(" %s, %s, %s |", percent(c.n[passed], c.n[draws]), percent(c.n[draws]-c.n[passed]-c.n[failed], c.n[draws]), percent(c.n[failed], c.n[draws]))
			}
			if row != "" {
				states(page, fmt.Sprintf("| %s (%d pairs) |%s\n", band.name, cells["25 "+band.name].pairs, row))
			}
		}
	}
	for _, n := range numbers {
		if c := tables["wands"][n+" above the accepted loss"].n; c[passed] > 0.025*c[draws] {
			t.Errorf("WANDS, %s queries: %v of %v draws of a loss above 5%% pass, above D096's 2.5%%", n, c[passed], c[draws])
		}
	}
	own, wands := tables["own"], tables["wands"]
	states(page, fmt.Sprintf("the verdict was settled, either way, in %s of the cases once that many were judged, and on [WANDS](#how-often-each-verdict-comes) in %s", percent(own["all"].n[settled], own["all"].n[asked]), percent(wands["all"].n[settled], wands["all"].n[asked])))
	states(page, fmt.Sprintf("it still passed in %s and %s.", percent(own["all"].n[passedDoubted], own["all"].n[doubted]), percent(wands["all"].n[passedDoubted], wands["all"].n[doubted])))
	states(page, fmt.Sprintf("passes in %s of the draws of 25 queries, %s of 50, %s of 100 and %s of 300", percent(most["own"]["25"], 1), percent(most["own"]["50"], 1), percent(most["own"]["100"], 1), percent(most["own"]["300"], 1)))
	states(page, fmt.Sprintf("from hybrid to dense in %s of the draws of 25 queries, and from hybrid-all to titleclass in %s of those of 50. With 100 and 300 queries the highest rates are %s and %s", percent(most["wands"]["25"], 1), percent(most["wands"]["50"], 1), percent(most["wands"]["100"], 1), percent(most["wands"]["300"], 1)))
	lost, gained := wands["100 above the accepted loss"].n, wands["100 a gain of more than 5%"].n
	states("README.md", fmt.Sprintf("a candidate more than 5%% worse passes in %.0f%% of tries with 100 queries, and one more than 5%% better in [%s]", 100*lost[passed]/lost[draws], percent(gained[passed], gained[draws])))
	few := wands["25 above the accepted loss"].n
	states("CHANGELOG.md", fmt.Sprintf("%s of the draws of 25 queries passed and %s of those of 100", percent(few[passed], few[draws]), percent(lost[passed], lost[draws])))
	for _, set := range []string{"wands", "own"} {
		row := ""
		for _, n := range numbers {
			c := tables[set][n].n
			row += fmt.Sprintf(" %s, %s, %s |", percent(c[passed], c[draws]), percent(c[draws]-c[passed]-c[failed], c[draws]), percent(c[failed], c[draws]))
		}
		states(log, map[string]string{"wands": "WANDS, 30 pairs", "own": "The six datasets, 370 pairs"}[set]+" |"+row+"\n")
	}
}
