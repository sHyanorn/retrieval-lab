package main

import (
	"fmt"
	"hash/fnv"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
)

var seasonResults = filepath.Join("..", "..", "results", "gate-seasons")

// bands are D093's sizes of a change over all queries of a dataset, each from
// its lower end up to, and without, its upper one.
var bands = [][2]float64{{0.0075, 0.015}, {0.015, 0.03}, {0.03, 0.07}, {0.07, 0.15}}

// band is the index in bands of a loss, or -1.
func band(loss float64) int {
	return slices.IndexFunc(bands, func(b [2]float64) bool { return b[0] <= loss && loss < b[1] })
}

// A season in which nothing changes has 12 releases, and a slow slide eight.
const seasonReleases, slideReleases = 12, 8

// seasonCells runs the cells of D093 on all processors. A cell is a line of a
// file of results/gate-seasons or results/gate-verdicts: its key, which seeds the cell's own random
// numbers, and its counts.
type seasonCells struct {
	wg    sync.WaitGroup
	slots chan bool
	lines []*string
}

func (c *seasonCells) run(key string, f func(r *rand.Rand) []int) {
	line := new(string)
	c.lines = append(c.lines, line)
	c.slots <- true
	c.wg.Go(func() {
		defer func() { <-c.slots }()
		h := fnv.New64a()
		h.Write([]byte(key))
		*line = key
		for _, n := range f(rand.New(rand.NewPCG(93, h.Sum64()))) {
			*line += "\t" + strconv.Itoa(n)
		}
	})
}

func (c *seasonCells) write(t *testing.T, path, header string) {
	t.Helper()
	c.wg.Wait()
	out := header + "\n"
	for _, line := range c.lines {
		out += *line + "\n"
	}
	if err := os.WriteFile(path, []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestSeasonRates measures what D093 and D094 register and writes it to
// results/gate-seasons: seasons.tsv, how many seasons of 12 releases that
// change nothing have a failure; losses.tsv, how many draws of a candidate that
// is worse, or better, by a given amount fail; slides.tsv, how many releases of
// a loss cut into eight ship; even.tsv, the same where every release changes
// every query; bounds.tsv, how often a loss is larger than the lower end of the
// interval allows. A release ships in these files when it does not fail, as
// gate-v0.4.0 had it. slides.tsv and even.tsv of results/gate-verdicts are of the
// same draws, where a release ships when it passes (D097). It takes some minutes, so it runs only with
// RL_SEASON_RATES set:
//
//	RL_SEASON_RATES=1 go test -run TestSeasonRates -v ./cmd/gate
func TestSeasonRates(t *testing.T) {
	if os.Getenv("RL_SEASON_RATES") == "" {
		t.Skip("set RL_SEASON_RATES to measure the rates of D093 and D094")
	}
	const seasons, draws, slides = 500, 200, 100
	noDrops := defaults()
	noDrops.countRule, noDrops.maxDrops = true, 0
	judge := func(base, cand []float64, groups map[string][]string, opt options) report {
		pairs := make([]pair, len(base))
		for i := range base {
			pairs[i] = pair{drawIDs[i], base[i], cand[i]}
		}
		return compare(pairs, groups, nil, nil, nil, opt)
	}
	// ships counts in n whether the gate fails the scores cand against base, and
	// returns whether it passes them, or, if a pass is not asked for, whether it
	// does not fail them.
	ships := func(n *int, base, cand []float64, asked bool) bool {
		v := judge(base, cand, nil, defaults()).Verdict
		if v == fail {
			*n++
		}
		return v == pass || v == cannotTell && !asked
	}
	// fails counts in n whether the gate fails the scores cand against base.
	fails := func(n *int, base, cand []float64, groups map[string][]string, opt options) bool {
		failed := judge(base, cand, groups, opt).Verdict == fail
		if failed {
			*n++
		}
		return failed
	}
	cells := func() *seasonCells { return &seasonCells{slots: make(chan bool, runtime.NumCPU())} }
	still, sizes, slow, even, bounds, slowPass, evenPass := cells(), cells(), cells(), cells(), cells(), cells(), cells()
	for _, d := range readGroupData(t) {
		all := len(d.qids)
		if all < 300 {
			continue
		}
		// draw gives the scores a and b of n queries of the dataset, drawn
		// with replacement and exchanged with probability 1/2 if swap is set.
		draw := func(r *rand.Rand, idx []int, a, b []float64, swap bool) (base, cand []float64) {
			base, cand = make([]float64, len(idx)), make([]float64, len(idx))
			for i, q := range idx {
				base[i], cand[i] = a[q], b[q]
				if swap && r.IntN(2) == 0 {
					base[i], cand[i] = cand[i], base[i]
				}
			}
			return base, cand
		}
		queries := func(r *rand.Rand, n int) []int {
			idx := make([]int, n)
			for i := range idx {
				idx[i] = r.IntN(all)
			}
			return idx
		}
		for _, n := range []int{25, 50, 100, 300} {
			still.run(fmt.Sprintf("%s\t%d\t%d", d.name, n, seasons), func(r *rand.Rand) []int {
				var inSeason, inRelease [3]int
				for range seasons {
					idx, groups := queries(r, n), map[string][]string{}
					for i := range idx {
						g := strconv.Itoa(r.IntN(4))
						groups[g] = append(groups[g], drawIDs[i])
					}
					before := inRelease
					for range seasonReleases {
						two := r.Perm(len(d.systems))
						base, cand := draw(r, idx, d.scores[d.systems[two[0]]], d.scores[d.systems[two[1]]], true)
						fails(&inRelease[0], base, cand, nil, defaults())
						fails(&inRelease[1], base, cand, groups, defaults())
						fails(&inRelease[2], base, cand, nil, noDrops)
					}
					for i := range inSeason {
						if inRelease[i] > before[i] {
							inSeason[i]++
						}
					}
				}
				return append(inSeason[:], inRelease[:]...)
			})
			for _, x := range d.systems {
				for _, y := range d.systems {
					a, b, change := d.scores[x], d.scores[y], 0.0
					for q := range a {
						change += (b[q] - a[q]) / float64(all)
					}
					if band(max(change, -change)) < 0 {
						continue
					}
					key := fmt.Sprintf("%s\t%s\t%s\t%+.6f\t%d", d.name, x, y, change, n)
					sizes.run(fmt.Sprintf("%s\t%d", key, draws), func(r *rand.Rand) []int {
						var c [2]int
						for range draws {
							base, cand := draw(r, queries(r, n), a, b, false)
							fails(&c[0], base, cand, nil, defaults())
							fails(&c[1], base, cand, nil, noDrops)
						}
						return c[:]
					})
					if change > 0 {
						continue
					}
					// The key, and so the draws, of the cell above.
					bounds.run(fmt.Sprintf("%s\t%d", key, draws), func(r *rand.Rand) []int {
						var c [3]int // larger losses, passes and both
						for range draws {
							base, cand := draw(r, queries(r, n), a, b, false)
							rep := judge(base, cand, nil, defaults())
							larger := change < rep.Interval[0]
							for i, hit := range []bool{larger, rep.Verdict != fail, larger && rep.Verdict != fail} {
								if hit {
									c[i]++
								}
							}
						}
						return c[:]
					})
					if band(-change) < 1 {
						continue
					}
					for _, way := range []string{"loss", "none"} {
						slide := func(r *rand.Rand, evenly, asked bool) []int {
							// The releases that ship and the seasons with a
							// failure, against the run released last, then
							// against that and the season's first.
							var c [4]int
							for range slides {
								from, to := draw(r, queries(r, n), a, b, way == "none")
								release := make([]int, n)
								for i := range release {
									release[i] = r.IntN(slideReleases)
								}
								for both := range 2 {
									last, failed := from, 0
									for s := range slideReleases {
										cand := slices.Clone(last)
										for i := range cand {
											if evenly {
												cand[i] += (to[i] - from[i]) / slideReleases
											} else if release[i] == s {
												cand[i] = to[i]
											}
										}
										if ships(&failed, last, cand, asked) && (both == 0 || ships(&failed, from, cand, asked)) {
											last = cand
											c[2*both]++
										}
									}
									c[2*both+1] += min(failed, 1)
								}
							}
							return c[:]
						}
						cell := fmt.Sprintf("%s\t%s\t%d", key, way, slides)
						slow.run(cell, func(r *rand.Rand) []int { return slide(r, false, false) })
						even.run(cell, func(r *rand.Rand) []int { return slide(r, true, false) })
						slowPass.run(cell, func(r *rand.Rand) []int { return slide(r, false, true) })
						evenPass.run(cell, func(r *rand.Rand) []int { return slide(r, true, true) })
					}
				}
			}
		}
	}
	for _, dir := range []string{seasonResults, verdictResults} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	still.write(t, filepath.Join(seasonResults, "seasons.tsv"), "dataset\tqueries\tseasons\tfailed\tfailed_4_groups\tfailed_max_drops_0\treleases_failed\treleases_failed_4_groups\treleases_failed_max_drops_0")
	sizes.write(t, filepath.Join(seasonResults, "losses.tsv"), "dataset\tbaseline\tcandidate\tchange\tqueries\tdraws\tfailed\tfailed_max_drops_0")
	const slideColumns = "dataset\tbaseline\tcandidate\tchange\tqueries\tdirection\tseasons\tshipped_last\tfailed_last\tshipped_both\tfailed_both"
	slow.write(t, filepath.Join(seasonResults, "slides.tsv"), slideColumns)
	even.write(t, filepath.Join(seasonResults, "even.tsv"), slideColumns)
	slowPass.write(t, filepath.Join(verdictResults, "slides.tsv"), slideColumns)
	evenPass.write(t, filepath.Join(verdictResults, "even.tsv"), slideColumns)
	bounds.write(t, filepath.Join(seasonResults, "bounds.tsv"), "dataset\tbaseline\tcandidate\tchange\tqueries\tdraws\tlarger\tpassed\tpassed_larger")
}

// TestStatedSeasonRates holds the tables of D093, of D094 and of docs/GATE.md
// on many releases to results/gate-seasons, and those of D097 and the page on the
// slow slide to results/gate-verdicts. The page recommends the second comparison,
// with the season's first run, by D093's rule: at 100 queries it has to keep back
// a quarter of a loss of 0.03 to 0.07 that ships without it.
func TestStatedSeasonRates(t *testing.T) {
	// sum adds up the counts of some lines, and each times its line's change.
	type sum struct{ n, weighted [7]float64 }
	// sums reads a file whose counts start at the column first, and whose
	// change is the column before the number of queries where it has one, and
	// adds up the lines of the same number of queries, band and direction.
	sums := func(name string, first int) map[string]sum {
		b, err := os.ReadFile(filepath.Join("..", "..", "results", filepath.FromSlash(name)))
		if err != nil {
			t.Fatal(err)
		}
		number := func(v string) float64 {
			n, err := strconv.ParseFloat(v, 64)
			if err != nil {
				t.Fatal(err)
			}
			return n
		}
		out := map[string]sum{}
		for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
			f := strings.Split(line, "\t")
			key, size := f[1], 0.0
			if first > 2 {
				change := number(f[3])
				size = max(change, -change)
				key = fmt.Sprint(f[4], " ", band(size), map[bool]string{true: " loss", false: " gain"}[change < 0])
			}
			if first == 6 {
				key = strings.Replace(key, "loss", f[5], 1)
			}
			s := out[key]
			for i, v := range f[first:] {
				s.n[i] += number(v)
				s.weighted[i] += number(v) * size
			}
			out[key] = s
		}
		return out
	}
	still, sizes, slow := sums("gate-seasons/seasons.tsv", 2), sums("gate-seasons/losses.tsv", 5), sums("gate-seasons/slides.tsv", 6)
	even, bounds := sums("gate-seasons/even.tsv", 6), sums("gate-seasons/bounds.tsv", 5)
	slowPass, evenPass := sums("gate-verdicts/slides.tsv", 6), sums("gate-verdicts/even.tsv", 6)
	percent := func(n, of float64) string {
		if p := 100 * n / of; p < 9.95 {
			return fmt.Sprintf("%.1f%%", p)
		}
		return fmt.Sprintf("%.0f%%", 100*n/of)
	}
	// thousands writes a count as the tables of D093 do.
	thousands := func(n float64) string {
		if n < 1000 {
			return fmt.Sprint(n)
		}
		return fmt.Sprintf("%d,%03d", int(n)/1000, int(n)%1000)
	}
	states := func(path, text string) {
		t.Helper()
		if !strings.Contains(string(document(t, path)), text) {
			t.Errorf("%s does not say %q", path, text)
		}
	}
	const page, log = "docs/GATE.md", "docs/DECISIONS.md"
	numbers := []string{"25", "50", "100", "300"}
	for _, n := range numbers {
		c := still[n].n
		states(page, fmt.Sprintf("| %s | %s | %s | %s |", n, percent(c[1], c[0]), percent(c[2], c[0]), percent(c[3], c[0])))
		row := "| " + n + " |"
		for _, failed := range c[1:4] {
			row += fmt.Sprintf(" %s (%.1f%%) |", thousands(failed), 100*failed/c[0])
		}
		states(log, fmt.Sprintf("%s %s, %s, %s |", row, thousands(c[4]), thousands(c[5]), thousands(c[6])))

		// The slides of D093 and D094, where a release ships when it does not
		// fail, then the same of D097, where it ships when it passes.
		row = "| " + n + " |"
		for i, cut := range []map[string]sum{slow, even, slowPass, evenPass} {
			loss, null := cut[n+" 2 loss"], cut[n+" 2 none"]
			all, last, both := slideReleases*loss.weighted[0], loss.weighted[1], loss.weighted[3]
			ships := func(w float64) string {
				return fmt.Sprintf("%.4f (%.1f%%)", w/slideReleases/loss.n[0], 100*w/all)
			}
			if i < 2 {
				states(log, fmt.Sprintf("| %s | %s, %s | %s, %s | %s, %s |", n, ships(last), ships(both), thousands(loss.n[2]), thousands(loss.n[4]), thousands(null.n[2]), thousands(null.n[4])))
				continue
			}
			row += fmt.Sprintf(" %s | %s |", percent(last, all), percent(both, all))
			states(log, fmt.Sprintf("| %s | %s, %s | %s, %s |", n, ships(last), ships(both), percent(null.n[1], slideReleases*null.n[0]), percent(null.n[3], slideReleases*null.n[0])))
		}
		states(page, row)
	}
	for i, b := range bands {
		for _, way := range []string{"loss", "gain"} {
			size := fmt.Sprintf("%s of %g to %g |", way, b[0], b[1])
			counts := "| " + size + " " + thousands(sizes[fmt.Sprint("25 ", i, " ", way)].n[0]) + " |"
			for _, n := range numbers {
				c := sizes[fmt.Sprint(n, " ", i, " ", way)].n
				counts += fmt.Sprintf(" %s, %s |", thousands(c[1]), thousands(c[2]))
			}
			states(log, counts)
		}
		row := fmt.Sprintf("| %g to %g | %s |", b[0], b[1], thousands(bounds[fmt.Sprint("25 ", i, " loss")].n[0]))
		for _, n := range numbers {
			c := bounds[fmt.Sprint(n, " ", i, " loss")].n
			row += fmt.Sprintf(" %s; %s of %s |", thousands(c[1]), thousands(c[3]), thousands(c[2]))
		}
		states(log, row)
	}
	// kept is the part of what ships at 100 queries that the second comparison
	// keeps back, and passes the releases that change nothing that pass.
	kept := func(cut map[string]sum) float64 {
		c := cut["100 2 loss"].weighted
		if kept := 1 - c[3]/c[1]; kept >= 0.25 {
			return kept
		}
		t.Errorf("the second comparison keeps back less than the quarter from which D093 recommends it")
		return 0
	}
	passes := func(cut map[string]sum, n string, both int) string {
		c := cut[n+" 2 none"].n
		return percent(c[1+2*both], slideReleases*c[0])
	}
	states(page, fmt.Sprintf("At 100 queries this keeps back %s of the loss that ships without it when each query changes once, and %s when every query changes each time. It costs releases that change nothing: at 100 queries %s of them pass in place of %s with the first spread, and %s in place of %s with the second. With 300 queries, %s and %s pass both.",
		percent(kept(slowPass), 1), percent(kept(evenPass), 1), passes(slowPass, "100", 1), passes(slowPass, "100", 0), passes(evenPass, "100", 1), passes(evenPass, "100", 0), passes(slowPass, "300", 1), passes(evenPass, "300", 1)))
}
