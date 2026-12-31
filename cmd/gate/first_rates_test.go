package main

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

// asked is a query of a draw of D116: its judgements by the place down to which
// the list to judge is judged for it, and that place, 0 where only the serving
// run's top 10 is. known is how many documents that is.
type asked struct {
	to           []taken
	known, place int
}

// firstLines are the lines of D116: whether documents are to be judged before
// more queries where the queries cannot tell.
var firstLines = []struct {
	name  string
	first func(draw []taken) bool
}{
	{"today", func([]taken) bool { return false }},
	{"left first", func([]taken) bool { return true }},
	{"left if it decides", func(draw []taken) bool { return byPlace(draw, false) != cannotTell }},
}

// judgeNext judges the next 300 documents of the draw's list, which goes by place
// and then by query, and returns how many it judged. It leaves the two documents
// that two runs have at one place of a query together.
func judgeNext(draw []asked) int {
	judged := 0
	for place := 1; place <= 10; place++ {
		for i, q := range draw {
			if q.place >= place {
				continue
			}
			n := q.to[place].listed - q.to[q.place].listed
			if judged+n > 300 {
				return judged
			}
			judged += n
			draw[i].place = place
		}
	}
	return judged
}

// follow does what the line asks for until the verdict is pass or fail or the team
// stops, or where until is set, to the first verdict of D116. It returns the
// verdict and the documents judged on the way.
func follow(draw *[]asked, first func(draw []taken) bool, until bool, more func() asked) (string, int) {
	docs := 0
	for {
		now, left := make([]taken, len(*draw)), 0
		for i, q := range *draw {
			now[i] = q.to[q.place]
			left += q.to[10].listed - q.to[q.place].listed
		}
		rep := reportOf(now, func(q taken) [2]float64 { return q.all })
		switch {
		case rep.Verdict == fail && left > 0 && byPlace(now, false) != fail: // D100
			docs += judgeNext(*draw)
			continue
		case rep.Verdict != cannotTell || until:
			if left == 0 && until {
				return pass, docs // nothing is left to choose from
			}
			return rep.Verdict, docs
		case left > 0 && first(now):
			docs += judgeNext(*draw)
			continue
		case rep.MoreQueries == 0 || len(*draw) >= 1000:
			return cannotTell, docs
		}
		for range min(rep.MoreQueries, 1000-len(*draw)) {
			q := more()
			q.place = 10
			docs += q.known + q.to[10].listed
			*draw = append(*draw, q)
		}
	}
}

// TestFirstToJudge measures what D116 registers on a directory of runs of
// scripts/gate-unjudged.py or scripts/gate-products.py, and writes
// results/gate-verdicts/first-SET.tsv. A line has the two systems, the candidate's
// change by the full qrels, the queries of a draw, the draws and those that count,
// and for each of the lines of D116 how many of these end right, wrong and at
// "cannot tell", and the documents judged. The last lines have the medians of the
// documents judged over all pairs:
//
//	RL_FIRST=../retrieval-lab-data/unjudged/nfcorpus go test -run TestFirstToJudge -v ./cmd/gate
func TestFirstToJudge(t *testing.T) {
	dir := os.Getenv("RL_FIRST")
	if dir == "" {
		t.Skip("set RL_FIRST to a directory of runs to measure the lines of D116")
	}
	const draws = 100
	c := readCollection(t, dir)
	var mu sync.Mutex
	var wg sync.WaitGroup
	slots := make(chan bool, 4)
	var rows []string
	spent := map[int][3][]int{}
	for _, x := range c.systems {
		for _, y := range c.systems {
			if x == y {
				continue
			}
			wg.Go(func() {
				slots <- true
				defer func() { <-slots }()
				var queries []asked
				for i, qid := range c.qids {
					if judged := firstJudged(c.full[qid], c.runs[x][i], 10); judged != nil {
						queries = append(queries, asked{to: take(c.full[qid], judged, c.runs[x][i], c.runs[y][i], 10, 1), known: len(judged)})
					}
				}
				sum := c.change(c.runs[x], c.runs[y])
				for _, n := range []int{50, 100} {
					counted, ends, docs := 0, [3]map[string]int{{}, {}, {}}, [3][]int{}
					r := seed(c.name, x, y, n)
					for range draws {
						draw := make([]asked, n)
						for i := range draw {
							draw[i] = queries[r.IntN(len(queries))]
						}
						if v, _ := follow(&draw, nil, true, nil); v != cannotTell {
							continue
						}
						counted++
						next := r.Uint64()
						for l, line := range firstLines {
							fresh := rand.New(rand.NewPCG(116, next)) // the same new queries for each line
							on := slices.Clone(draw)
							v, judged := follow(&on, line.first, false, func() asked { return queries[fresh.IntN(len(queries))] })
							end := "wrong"
							if v == cannotTell {
								end = v
							} else if v == pass && sum.Change >= -0.05*sum.Baseline || v == fail && sum.Change < 0 {
								end = "right"
							}
							ends[l][end]++
							docs[l] = append(docs[l], judged)
						}
					}
					row := fmt.Sprintf("%s\t%s\t%s\t%.4f\t%+.4f\t%d\t%d\t%d", c.name, x, y, sum.Baseline, sum.Change, n, draws, counted)
					for l := range firstLines {
						total := 0
						for _, d := range docs[l] {
							total += d
						}
						row += fmt.Sprintf("\t%d\t%d\t%d\t%d", ends[l]["right"], ends[l]["wrong"], ends[l][cannotTell], total)
					}
					mu.Lock()
					rows = append(rows, row)
					all := spent[n]
					for l := range all {
						all[l] = append(all[l], docs[l]...)
					}
					spent[n] = all
					mu.Unlock()
				}
			})
		}
	}
	wg.Wait()
	slices.Sort(rows)
	out := "dataset\tserving\tcandidate\tbaseline\tchange\tqueries\tdraws\tcounted"
	for _, line := range firstLines {
		for _, column := range []string{"right", "wrong", "cannot tell", "documents"} {
			out += "\t" + line.name + ": " + column
		}
	}
	out += "\n" + strings.Join(rows, "\n") + "\n"
	for _, n := range []int{50, 100} {
		out += fmt.Sprintf("%s\tall\tmedian\t\t\t%d\t\t%d", c.name, n, len(spent[n][0]))
		for l := range firstLines {
			d := slices.Sorted(slices.Values(spent[n][l]))
			out += fmt.Sprintf("\t\t\t\t%d", d[len(d)/2])
		}
		out += "\n"
	}
	if err := os.WriteFile(filepath.Join(verdictResults, "first-"+c.name+".tsv"), []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
}
