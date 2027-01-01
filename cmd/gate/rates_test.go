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

var verdictResults = filepath.Join("..", "..", "results", "gate-verdicts")

// TestVerdictRates measures what D096 registers, as D098 corrects it, on WANDS,
// on the six datasets of D093 and on ESCI, and writes it to
// results/gate-verdicts. In wands.tsv, own.tsv and esci.tsv, for each ordered
// pair of two systems and each number of queries, stand the draws that pass and
// that fail. Of the first 200 draws that end with "cannot tell", those whose
// line asks for a number of queries count as asked, and as settled when the
// verdict is another once as many are drawn on top. Those whose line says that
// more queries would probably not pass the candidate count as doubted, and as
// passed_doubted when it does pass with the number that the same formula gives.
//
// The files that end with -topup.tsv have the pairs whose loss is 5% to 10%, and
// start with 100 queries: the draws that pass at once, those that pass at once
// or when judged a second time with as many on top as the line asks for, and
// those that pass at some step when 100 are added and judged until the verdict
// is settled or there are 1,000.
//
// The scores of WANDS and ESCI are made by scripts/gate-products.py:
//
//	RL_VERDICT_RATES=wands go test -run TestVerdictRates -v ./cmd/gate
func TestVerdictRates(t *testing.T) {
	set := os.Getenv("RL_VERDICT_RATES")
	var data []*groupData
	draws := 1000
	switch set {
	case "":
		t.Skip("set RL_VERDICT_RATES to wands, own or esci to measure the rates of D096")
	case "wands":
		data, draws = []*groupData{readProducts(t, set)}, 2000
	case "esci":
		data = []*groupData{readProducts(t, set)}
	case "own":
		data = readGroupData(t)
	default:
		t.Fatalf("RL_VERDICT_RATES is %q, want wands, own or esci", set)
	}
	const extended = 200
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	topup := &seasonCells{slots: cells.slots}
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
				key := fmt.Sprintf("%s\t%s\t%s\t%.6f\t%+.6f", d.name, x, y, mean, change)
				// grow draws queries on top of base and cand, up to n of them
				// and to as many as drawIDs has, and judges them.
				grow := func(r *rand.Rand, base, cand *[]float64, n int) report {
					for len(*base) < min(n, len(drawIDs)) {
						q := r.IntN(all)
						*base, *cand = append(*base, a[q]), append(*cand, b[q])
					}
					return judgeScores(*base, *cand, nil, defaults())
				}
				for _, n := range []int{25, 50, 100, 300} {
					cells.run(fmt.Sprintf("%s\t%d\t%d", key, n, draws), func(r *rand.Rand) []int {
						var passed, failed, asked, settled, doubted, passedDoubted int
						for range draws {
							var base, cand []float64
							rep := grow(r, &base, &cand, n)
							switch {
							case rep.Verdict == pass:
								passed++
							case rep.Verdict == fail:
								failed++
							case asked+doubted < extended:
								then := grow(r, &base, &cand, n+rep.moreQueries(rep.MaxLoss, 0)).Verdict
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
				if rel := change / mean; rel >= -0.05 || rel < -0.10 {
					continue
				}
				topup.run(fmt.Sprintf("%s\t%d", key, draws), func(r *rand.Rand) []int {
					var atOnce, onSecond, byStep int
					for range draws {
						var base, cand []float64
						first := grow(r, &base, &cand, 100)
						if first.Verdict == pass {
							atOnce++
							onSecond++
							byStep++
						}
						if first.Verdict != cannotTell {
							continue
						}
						stepBase, stepCand := slices.Clone(base), slices.Clone(cand)
						if first.MoreQueries > 0 && grow(r, &base, &cand, 100+first.MoreQueries).Verdict == pass {
							onSecond++
						}
						for n, v := 200, cannotTell; n <= 1000 && v == cannotTell; n += 100 {
							if v = grow(r, &stepBase, &stepCand, n).Verdict; v == pass {
								byStep++
							}
						}
					}
					return []int{atOnce, onSecond, byStep}
				})
			}
		}
	}
	cells.write(t, set+".tsv", "dataset\tbaseline\tcandidate\tmean\tchange\tqueries\tdraws\tpassed\tfailed\tasked\tsettled\tdoubted\tpassed_doubted")
	topup.write(t, set+"-topup.tsv", "dataset\tbaseline\tcandidate\tmean\tchange\tdraws\tpassed_at_100\tpassed_topped_up\tpassed_by_step")
}

// readProducts reads the nDCG@10 of each query of WANDS or ESCI for six systems,
// which scripts/gate-products.py writes, with - where a system found nothing.
func readProducts(t *testing.T, set string) *groupData {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(verdictResults, set+"-queries.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")
	d := &groupData{name: set, systems: strings.Split(lines[0], "\t")[1:], scores: map[string][]float64{}}
	for _, line := range lines[1:] {
		f := strings.Split(line, "\t")
		for i, s := range d.systems {
			v := 0.0
			if f[i+1] != "-" {
				if v, err = strconv.ParseFloat(f[i+1], 64); err != nil {
					t.Fatal(err)
				}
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
	for _, set := range []string{"wands", "esci", "own"} {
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
				states(page, fmt.Sprintf("| %s (%d pairs) |%s", band.name, cells["25 "+band.name].pairs, row))
			}
		}
	}
	for _, n := range numbers {
		if c := tables["wands"][n+" above the accepted loss"].n; c[passed] > 0.025*c[draws] {
			t.Errorf("WANDS, %s queries: %v of %v draws of a loss above 5%% pass, above D096's 2.5%%", n, c[passed], c[draws])
		}
	}
	own, wands, esci := tables["own"], tables["wands"], tables["esci"]
	states(page, fmt.Sprintf("the verdict was settled, either way, in %s of the cases once that many were judged, and on [WANDS](#how-often-each-verdict-comes) in %s", percent(own["all"].n[settled], own["all"].n[asked]), percent(wands["all"].n[settled], wands["all"].n[asked])))
	states(page, fmt.Sprintf("it still passed in %s and %s.", percent(own["all"].n[passedDoubted], own["all"].n[doubted]), percent(wands["all"].n[passedDoubted], wands["all"].n[doubted])))
	states(page, fmt.Sprintf("passes in %s of the draws of 25 queries, %s of 50, %s of 100 and %s of 300", percent(most["own"]["25"], 1), percent(most["own"]["50"], 1), percent(most["own"]["100"], 1), percent(most["own"]["300"], 1)))
	states(page, fmt.Sprintf("from hybrid to dense in %s of the draws of 25 queries, and from hybrid-all to titleclass in %s of those of 50. With 100 and 300 queries the highest rates are %s and %s", percent(most["wands"]["25"], 1), percent(most["wands"]["50"], 1), percent(most["wands"]["100"], 1), percent(most["wands"]["300"], 1)))
	// lose and gain are the shares of the draws of n queries that pass, of the
	// candidates that lose and that gain more than 5%.
	lose := func(cells map[string]*counts, n string) string {
		c := cells[n+" above the accepted loss"].n
		return percent(c[passed], c[draws])
	}
	gain := func(cells map[string]*counts, n string) string {
		c := cells[n+" a gain of more than 5%"].n
		return percent(c[passed], c[draws])
	}
	open := func(cells map[string]*counts, n string) string {
		c := cells[n].n
		return percent(c[draws]-c[passed]-c[failed], c[draws])
	}
	states("README.md", fmt.Sprintf("a candidate more than 5%% worse passes in %s of tries on Wayfair's product searches and %s on Amazon's, and one more than 5%% better in %s and [%s]", lose(wands, "100"), lose(esci, "100"), gain(wands, "100"), gain(esci, "100")))
	states("CHANGELOG.md", fmt.Sprintf("%s of the draws of 25 queries passed and %s of those of 100", lose(wands, "25"), lose(wands, "100")))
	for _, set := range []string{"wands", "own", "esci"} {
		row := ""
		for _, n := range numbers {
			c := tables[set][n].n
			row += fmt.Sprintf(" %s, %s, %s |", percent(c[passed], c[draws]), open(tables[set], n), percent(c[failed], c[draws]))
		}
		states(log, map[string]string{"wands": "WANDS, 30 pairs", "own": "The six datasets, 370 pairs", "esci": "ESCI, 30 pairs"}[set]+" |"+row)

		// The top-ups of the pairs that lose 5% to 10%.
		b, err := os.ReadFile(filepath.Join(verdictResults, set+"-topup.tsv"))
		if err != nil {
			t.Fatal(err)
		}
		var n [4]float64
		for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
			for i, v := range strings.Split(line, "\t")[5:] {
				k, err := strconv.ParseFloat(v, 64)
				if err != nil {
					t.Fatal(err)
				}
				n[i] += k
			}
		}
		states(page, fmt.Sprintf("| %s | %s | %s | %s |", map[string]string{"wands": "WANDS", "own": "The repository's runs", "esci": "ESCI"}[set], percent(n[1], n[0]), percent(n[2], n[0]), percent(n[3], n[0])))
	}
}

// TestEmptyAnswers counts what becomes of a candidate that is the serving run,
// NQ's hybrid search, but for the queries that failed and that its export wrote as
// answered with nothing (D112). It writes results/gate-verdicts/empty.tsv: the share
// of the queries that failed, the queries of a draw, the draws, those that pass and
// those that fail, and the same by the rule of gate-v0.6.0, which failed a candidate
// for a single such query that had scored 0.5 or more:
//
//	RL_EMPTY_ANSWERS=1 go test -run TestEmptyAnswers -v ./cmd/gate
func TestEmptyAnswers(t *testing.T) {
	if os.Getenv("RL_EMPTY_ANSWERS") == "" {
		t.Skip("set RL_EMPTY_ANSWERS to count what becomes of queries written as empty")
	}
	const draws = 10000
	data := readGroupData(t)
	scores := data[slices.IndexFunc(data, func(d *groupData) bool { return d.name == "nq" })].scores["hybrid"]
	cells := &seasonCells{slots: make(chan bool, runtime.NumCPU())}
	for _, share := range []float64{0.01, 0.02, 0.05} {
		for _, n := range []int{100, 300} {
			cells.run(fmt.Sprintf("%g\t%d\t%d", share, n, draws), func(r *rand.Rand) []int {
				counts := make([]int, 4)
				for range draws {
					base, cand, high := make([]float64, n), make([]float64, n), false
					for i := range base {
						base[i] = scores[r.IntN(len(scores))]
						if cand[i] = base[i]; r.Float64() < share {
							cand[i], high = 0, high || worseByDrop(base[i], 0, 0.5)
						}
					}
					verdict := judgeScores(base, cand, nil, defaults()).Verdict
					for i, v := range []string{verdict, map[bool]string{true: fail, false: verdict}[high]} {
						switch v {
						case pass:
							counts[2*i]++
						case fail:
							counts[2*i+1]++
						}
					}
				}
				return counts
			})
		}
	}
	cells.write(t, "empty.tsv", "share\tqueries\tdraws\tpassed\tfailed\tpassed_060\tfailed_060")
}

// The table on searches that failed is that of empty.tsv.
func TestStatedEmptyAnswers(t *testing.T) {
	b, err := os.ReadFile(filepath.Join(verdictResults, "empty.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	cells := map[string][2]string{} // by the share and the queries: those that pass now and before
	for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
		f := strings.Split(line, "\t")
		var n [3]float64
		for i, c := range []int{2, 3, 5} {
			if n[i], err = strconv.ParseFloat(f[c], 64); err != nil {
				t.Fatal(err)
			}
		}
		cells[f[0]+" "+f[1]] = [2]string{share(n[1], n[0]), share(n[2], n[0])}
	}
	for name, s := range map[string]string{"1%": "0.01", "2%": "0.02", "5%": "0.05"} {
		few, many := cells[s+" 100"], cells[s+" 300"]
		says(t, "docs/GATE.md", fmt.Sprintf("| %s | %s, %s | %s, %s |\n", name, few[0], few[1], many[0], many[1]))
	}
	c := cells["0.02 300"]
	says(t, "CHANGELOG.md", fmt.Sprintf("for 2%% of failed searches passes in %s of the tries of 300 queries, where %s passed before", c[0], c[1]))
}
