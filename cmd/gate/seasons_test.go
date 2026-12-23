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
// file of results/gate-seasons: its key, which seeds the cell's own random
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

func (c *seasonCells) write(t *testing.T, name, header string) {
	t.Helper()
	c.wg.Wait()
	out := header + "\n"
	for _, line := range c.lines {
		out += *line + "\n"
	}
	if err := os.WriteFile(filepath.Join(seasonResults, name), []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestSeasonRates measures what D093 registers and writes it to
// results/gate-seasons: seasons.tsv, how many seasons of 12 releases that
// change nothing have a failure; losses.tsv, how many draws of a candidate that
// is worse, or better, by a given amount fail; slides.tsv, how many releases of
// a loss cut into eight ship. It takes some minutes, so it runs only with
// RL_SEASON_RATES set:
//
//	RL_SEASON_RATES=1 go test -run TestSeasonRates -v ./cmd/gate
func TestSeasonRates(t *testing.T) {
	if os.Getenv("RL_SEASON_RATES") == "" {
		t.Skip("set RL_SEASON_RATES to measure the rates of D093")
	}
	const seasons, draws, slides = 500, 200, 100
	noDrops := defaults()
	noDrops.countRule, noDrops.maxDrops = true, 0
	// fails counts in n whether the gate fails the scores cand against base.
	fails := func(n *int, base, cand []float64, groups map[string][]string, opt options) bool {
		pairs := make([]pair, len(base))
		for i := range base {
			pairs[i] = pair{drawIDs[i], base[i], cand[i]}
		}
		failed := !compare(pairs, groups, nil, nil, nil, opt).Pass
		if failed {
			*n++
		}
		return failed
	}
	cells := func() *seasonCells { return &seasonCells{slots: make(chan bool, runtime.NumCPU())} }
	still, sizes, slow := cells(), cells(), cells()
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
					if band(-change) < 1 {
						continue
					}
					for _, way := range []string{"loss", "none"} {
						slow.run(fmt.Sprintf("%s\t%s\t%d", key, way, slides), func(r *rand.Rand) []int {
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
											if release[i] == s {
												cand[i] = to[i]
											}
										}
										if !fails(&failed, last, cand, nil, defaults()) && (both == 0 || !fails(&failed, from, cand, nil, defaults())) {
											last = cand
											c[2*both]++
										}
									}
									c[2*both+1] += min(failed, 1)
								}
							}
							return c[:]
						})
					}
				}
			}
		}
	}
	if err := os.MkdirAll(seasonResults, 0o755); err != nil {
		t.Fatal(err)
	}
	still.write(t, "seasons.tsv", "dataset\tqueries\tseasons\tfailed\tfailed_4_groups\tfailed_max_drops_0\treleases_failed\treleases_failed_4_groups\treleases_failed_max_drops_0")
	sizes.write(t, "losses.tsv", "dataset\tbaseline\tcandidate\tchange\tqueries\tdraws\tfailed\tfailed_max_drops_0")
	slow.write(t, "slides.tsv", "dataset\tbaseline\tcandidate\tchange\tqueries\tdirection\tseasons\tshipped_last\tfailed_last\tshipped_both\tfailed_both")
}
