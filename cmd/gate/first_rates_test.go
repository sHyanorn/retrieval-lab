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
// to the files, today's line beside "left first".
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
			if row := fmt.Sprintf("  | %s, %s | %d | %.1f%%, %.1f%% | %d, %d | %.0f, %.0f |\n", name, part.name, drawn, share(sum[0]), share(sum[4]), sum[1], sum[5],
				float64(sum[3])/float64(sum[0]), float64(sum[7])/float64(sum[4])); !strings.Contains(doc, row) {
				t.Errorf("docs/DECISIONS.md does not say %q", row)
			}
		}
	}
}

// TestStatedOutcomes holds the shares of candidates that pass and fail when a team
// does what the last line says to the counts of scripts/gate-outcomes.py: D116's
// table, and what docs/GATE.md and CHANGELOG.md say of a loss of 5% to 8%.
func TestStatedOutcomes(t *testing.T) {
	const first050, end050, firstBoth, listed, end = 0, 2, 4, 8, 10 // the columns of a pass, each with its failures next
	rows := table(t, "outcomes.tsv")
	// shares has the mean over the pairs of a loss, each with the same weight.
	shares := func(from, to float64, queries, set string) (pairs, draws, differ int, mean [12]float64) {
		for _, f := range rows {
			change, err := strconv.ParseFloat(strings.TrimSuffix(f[3], "%"), 64)
			if err != nil {
				t.Fatal(err)
			}
			if change < from || change >= to || f[4] != queries || set != "" && f[0] != set {
				continue
			}
			n := count(t, f[5])
			pairs, draws, differ = pairs+1, draws+n, differ+count(t, f[18])
			for i := range mean {
				mean[i] += 100 * float64(count(t, f[6+i])) / float64(n)
			}
		}
		for i := range mean {
			mean[i] /= float64(pairs)
		}
		return pairs, draws, differ, mean
	}
	const decisions, page, changes = "docs/DECISIONS.md", "docs/GATE.md", "CHANGELOG.md"
	says := func(doc, format string, args ...any) {
		if want := fmt.Sprintf(format, args...); !strings.Contains(strings.ReplaceAll(string(document(t, doc)), "\r\n", "\n"), want) {
			t.Errorf("%s does not say %q", doc, want)
		}
	}
	of, drawn := map[string][2][12]float64{}, 0
	for _, part := range []struct {
		name     string
		from, to float64
	}{{"a loss above 8%", -100, -8}, {"a loss of 5% to 8%", -8, -5}, {"a loss up to 5%", -5, 0}, {"better", 0, math.Inf(1)}} {
		var both [2][12]float64
		for i, queries := range []string{"50", "100"} {
			pairs, draws, differ, mean := shares(part.from, part.to, queries, "")
			row := fmt.Sprintf("  | %s, %s | %d | %d |", part.name, queries, pairs, draws)
			for j := 0; j < len(mean); j += 2 {
				row += fmt.Sprintf(" %.2f%%, %.2f%% |", mean[j], mean[j+1])
			}
			says(decisions, "%s\n", row)
			if differ != 0 {
				t.Errorf("%s, %s queries: %d draws differ on a pass", part.name, queries, differ)
			}
			both[i], drawn = mean, drawn+draws
		}
		of[part.name] = both
	}
	worse, better := of["a loss of 5% to 8%"], of["better"]
	pair := func(format string, of [2][12]float64, column int) string {
		return fmt.Sprintf(format, of[0][column], of[1][column])
	}
	highest := [2][12]float64{}
	for _, set := range append([]string{"wands"}, fiveSets...) {
		for i, queries := range []string{"50", "100"} {
			if _, _, _, mean := shares(-8, -5, queries, strings.ToLower(set)); mean[end] > highest[i][end] {
				highest[i] = mean
			}
		}
	}
	says(decisions, "In none of the %d,%03d draws", drawn/1000, drawn%1000)
	says(decisions, "From 50 queries %.2f%% pass at the first look with both top 10s judged, and %.2f%% at the end", highest[0][firstBoth], highest[0][end])
	says(decisions, "in %s of the draws of those that lose 5%% to 8%%, and in %s of those of the better ones", pair("%.0f%% and %.0f%%", worse, first050+1), pair("%.0f%% and %.0f%%", better, first050+1))
	says(decisions, "So %s of the better ones passed in the end, where %s do now", pair("%.0f%% and %.0f%%", better, end050), pair("%.0f%% and %.0f%%", better, end))
	if worse[0][listed] != worse[0][firstBoth] || worse[1][listed] != worse[1][firstBoth] || worse[0][end050] > 0.2 {
		t.Errorf("a loss of 5%% to 8%%: %v", worse)
	}
	says(page, "%.1f%% of the draws of 50 queries pass and %.1f%% of those of 100", worse[0][firstBoth], worse[1][firstBoth])
	says(page, "does: %s, and on the collection with the most %s.", pair("%.1f%% and %.1f%%", worse, end), pair("%.1f%% and %.1f%%", highest, end))
	says(changes, "passes in %s with 100", pair("%.1f%% of the draws that start with 50 queries and in %.1f%%", worse, end))
	says(changes, "%s of the better ones among them", pair("%.0f%% and %.0f%%", better, first050+1))
}

// TestStatedDepths holds D119's table to the counts of scripts/gate-depths.py.
func TestStatedDepths(t *testing.T) {
	doc := strings.ReplaceAll(string(document(t, "docs/DECISIONS.md")), "\r\n", "\n")
	kinds := []struct {
		name  string
		equal int   // the column of 100 documents in both runs, with that of 10 next
		other []int // the columns of other numbers
	}{{"10 against 15 or 19", 4, []int{6, 7, 8, 9}}, {"10 against 100", 4, []int{10, 11}}, {"10 against 100, where 55% of the queries find 3 to 9", 12, []int{14, 15}}}
	var silent, errors [2][3]int
	var twice, passes [3]int // of the silent ones before, one search twice and a pass
	pairs, alone := 0, 0
	for i, name := range []string{"depths-before.tsv", "depths-after.tsv"} {
		pairs, alone = 0, 0
		for _, f := range table(t, name) {
			if f[4] == "x" || f[5] == "x" {
				continue
			}
			pairs++
			if f[1] == f[2] {
				alone++
			}
			for k, kind := range kinds {
				for _, c := range kind.other {
					switch f[c] {
					case "E":
						errors[i][k]++
					case f[kind.equal], f[kind.equal+1]:
					default:
						silent[i][k]++
						if i == 0 && f[1] == f[2] {
							twice[k]++
						}
						if i == 0 && f[c] == "p" {
							passes[k]++
						}
					}
				}
			}
		}
	}
	want := []string{
		fmt.Sprintf("That gives %d ordered pairs of runs, %d of them one search beside itself", pairs, alone),
		fmt.Sprintf("Of the %d silent ones %d are one search beside itself, and %d are a pass. Of the %d it is %d and none\n", silent[0][0], twice[0], passes[0], silent[0][2], twice[2]),
	}
	for k, kind := range kinds {
		want = append(want, fmt.Sprintf("    | %s | %d | %d, %d | %d, %d |\n", kind.name, pairs*len(kind.other), silent[0][k], errors[0][k], silent[1][k], errors[1][k]))
	}
	for _, want := range want {
		if !strings.Contains(doc, want) || passes[2] != 0 {
			t.Errorf("docs/DECISIONS.md does not say %q", want)
		}
	}
}
