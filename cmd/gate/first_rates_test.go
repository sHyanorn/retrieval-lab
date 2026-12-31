package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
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

// TestStatedFirstToJudge holds D116's tables to the files, and "left first" to its
// criteria on each dataset.
func TestStatedFirstToJudge(t *testing.T) {
	doc := strings.ReplaceAll(string(document(t, "docs/DECISIONS.md")), "\r\n", "\n")
	five := make([][4]int, len(firstLines))
	drawn := 0
	row := func(name string, counted int, lines [][4]int) string {
		row := fmt.Sprintf("  | %s | %d |", name, counted)
		for _, c := range lines {
			share := func(n int) float64 { return 100 * float64(n) / float64(counted) }
			row += fmt.Sprintf(" %.1f%%, %.1f%%, %.1f%%, %.0f |", share(c[0]), share(c[1]), share(c[2]), float64(c[3])/float64(c[0]))
		}
		return row + "\n"
	}
	for i, name := range []string{"SciFact", "NFCorpus", "ArguAna", "SCIDOCS", "FiQA", "WANDS", "ESCI"} {
		counted, lines, medians := 0, make([][4]int, len(firstLines)), ""
		for _, f := range table(t, "first-"+strings.ToLower(name)+".tsv") {
			if f[1] == "all" {
				medians += fmt.Sprintf(" %s, %s, %s |", f[11], f[15], f[19])
				continue
			}
			counted += count(t, f[7])
			for l := range lines {
				for j := range lines[l] {
					lines[l][j] += count(t, f[8+4*l+j])
				}
			}
		}
		if i < len(fiveSets) {
			drawn += counted
			for l := range lines {
				for j := range lines[l] {
					five[l][j] += lines[l][j]
				}
			}
		}
		today, first := lines[0], lines[1]
		if 100*(today[0]-first[0]) > counted || first[3]*today[0] >= today[3]*first[0] {
			t.Errorf("%s: left first %v against today %v misses a criterion", name, first, today)
		}
		for _, row := range []string{row(name, counted, lines), "  | " + name + " |" + medians + "\n"} {
			if !strings.Contains(doc, row) {
				t.Errorf("docs/DECISIONS.md does not say %q", row)
			}
		}
	}
	if row := row("the first five", drawn, five); !strings.Contains(doc, row) {
		t.Errorf("docs/DECISIONS.md does not say %q", row)
	}
}

// TestStatedFirstByLoss holds D116's table of the draws by the candidate's true loss
// to the files, today's line beside "left first", and what docs/GATE.md says of it.
func TestStatedFirstByLoss(t *testing.T) {
	doc := strings.ReplaceAll(string(document(t, "docs/DECISIONS.md")), "\r\n", "\n")
	parts := []struct {
		name     string
		from, to float64 // the change as a share of the serving run's mean, at least from and below to
	}{{"a loss above 8%", -1, -0.08}, {"a loss of 5% to 8%", -0.08, -0.05}, {"both, a loss above 5%", -1, -0.05}, {"a loss up to 5%", -0.05, 0}, {"better", 0, math.Inf(1)}}
	for name, sets := range map[string][]string{"the first five": fiveSets, "WANDS and ESCI": {"wands", "esci"}} {
		for _, part := range parts {
			drawn, sum := 0, [8]int{} // right, wrong, "cannot tell" and documents, by today's line and by the other
			for _, set := range sets {
				for _, f := range table(t, "first-"+set+".tsv") {
					if f[1] == "all" {
						continue
					}
					base, err := strconv.ParseFloat(f[3], 64)
					change, err2 := strconv.ParseFloat(f[4], 64)
					if err != nil || err2 != nil {
						t.Fatal(err, err2)
					}
					if share := change / base; share >= part.from && share < part.to {
						drawn += count(t, f[7])
						for j := range sum {
							sum[j] += count(t, f[8+j])
						}
					}
				}
			}
			share := func(n int) float64 { return 100 * float64(n) / float64(drawn) }
			if said := fmt.Sprintf("passed in %.1f%% of these draws in place of %.1f%%", share(sum[5]), share(sum[1])); name == "the first five" && part.name == "both, a loss above 5%" && !strings.Contains(string(document(t, "docs/GATE.md")), said) {
				t.Errorf("docs/GATE.md does not say %q", said)
			}
			if row := fmt.Sprintf("  | %s, %s | %d | %.1f%%, %.1f%% | %d, %d | %.0f, %.0f |\n", name, part.name, drawn, share(sum[0]), share(sum[4]), sum[1], sum[5],
				float64(sum[3])/float64(sum[0]), float64(sum[7])/float64(sum[4])); !strings.Contains(doc, row) {
				t.Errorf("docs/DECISIONS.md does not say %q", row)
			}
		}
	}
}
