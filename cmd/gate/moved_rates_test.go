package main

import (
	"cmp"
	"fmt"
	"hash/fnv"
	"maps"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// farthest is how many places off the check of D115 looks.
const farthest = 10

// movedWays are the ways A, B and C of D115 to add up an answer: what it gives
// when o of its first 10 documents are listed for the query d places on, and w for
// its own.
var movedWays = [3]func(o, w int) int{
	func(o, w int) int { return map[bool]int{true: 1, false: -1}[o > w] },
	func(o, w int) int { return map[bool]int{true: 1, false: -1}[o > 2*w] },
	func(o, w int) int { return o - w - 1 },
}

type docSet map[int32]bool

// movedScores is the highest sum over a stretch of a list, by each way, where the
// answer at place i is answers[i] and the qrels list judged[i] for the query there.
func movedScores(answers [][]int32, judged []docSet) (best [3]int) {
	listed := docSet{}
	for _, j := range judged {
		maps.Copy(listed, j)
	}
	var sum [3][2*farthest + 1]int
	for i, docs := range answers {
		if !slices.ContainsFunc(docs, func(d int32) bool { return listed[d] }) {
			continue
		}
		var fits [2*farthest + 1]int
		for d := range fits {
			if j := i + d - farthest; j >= 0 && j < len(judged) {
				for _, doc := range docs {
					if judged[j][doc] {
						fits[d]++
					}
				}
			}
		}
		for w, way := range movedWays {
			for d, o := range fits {
				if d != farthest {
					sum[w][d] = max(0, sum[w][d]+way(o, fits[farthest]))
					best[w] = max(best[w], sum[w][d])
				}
			}
		}
	}
	return best
}

// lists is a collection for D115: the first 10 documents of each run, and what
// each qrels list, by query in the order of queries.json, with the documents as
// numbers, and the orders of the queries.
type lists struct {
	collection
	texts  []string
	top    map[string][][]int32
	judged map[string][]docSet // "given", or the run whose first 10 are judged
	orders map[string][]int    // "sent", "alphabet" and "topic"
	near   []int               // how many documents each query of the order by topic shares with the one before
	number int                 // of the documents that any of the runs holds, which are numbered first
}

func readLists(t *testing.T, dir string) lists {
	t.Helper()
	l := lists{collection: readCollection(t, dir), top: map[string][][]int32{}, judged: map[string][]docSet{}, orders: map[string][]int{}}
	queries, err := read(filepath.Join(dir, "queries.json"), eval.ReadQueries)
	if err != nil {
		t.Fatal(err)
	}
	at := map[string]int{}
	for i, qid := range l.qids {
		at[qid] = i
	}
	numbers := map[string]int32{}
	for i, doc := range l.docs {
		numbers[doc] = int32(i) //nolint:gosec // far fewer documents
	}
	l.number = len(l.docs)
	sent := slices.DeleteFunc(queries.IDs, func(qid string) bool { return l.full[qid] == nil })
	var deep [][]eval.Hit // the dense run
	for _, qid := range sent {
		l.texts = append(l.texts, queries.Text[qid])
		given := docSet{}
		for doc := range l.full[qid] {
			if _, ok := numbers[doc]; !ok {
				numbers[doc] = int32(len(numbers)) //nolint:gosec // far fewer documents
			}
			given[numbers[doc]] = true
		}
		l.judged["given"] = append(l.judged["given"], given)
		for _, s := range l.systems {
			var docs []int32
			hits, known := l.runs[s][at[qid]], docSet{}
			for _, h := range hits[:min(10, len(hits))] {
				docs, known[numbers[h.DocID]] = append(docs, numbers[h.DocID]), true
			}
			l.top[s], l.judged[s] = append(l.top[s], docs), append(l.judged[s], known)
		}
		deep = append(deep, l.runs["dense"][at[qid]])
	}
	for i := range sent {
		l.orders["sent"] = append(l.orders["sent"], i)
	}
	l.orders["alphabet"] = slices.Clone(l.orders["sent"])
	slices.SortStableFunc(l.orders["alphabet"], func(a, b int) int {
		return cmp.Compare(strings.ToLower(l.texts[a]), strings.ToLower(l.texts[b]))
	})
	holds := map[string][]int{}
	for i, hits := range deep {
		for _, h := range hits {
			holds[h.DocID] = append(holds[h.DocID], i)
		}
	}
	used, first := make([]bool, len(sent)), 0
	for i := 0; len(l.orders["topic"]) < len(sent); {
		used[i] = true
		l.orders["topic"] = append(l.orders["topic"], i)
		shared, next := map[int]int{}, -1
		for _, h := range deep[i] {
			for _, j := range holds[h.DocID] {
				if !used[j] {
					shared[j]++
				}
			}
		}
		for j, n := range shared {
			if next < 0 || n > shared[next] || n == shared[next] && j < next {
				next = j
			}
		}
		l.near = append(l.near, shared[next])
		for ; next < 0 && first < len(sent); first++ {
			if !used[first] {
				next = first
			}
		}
		i = next
	}
	return l
}

// seed is a random source for a part of a count.
func seed(parts ...any) *rand.Rand {
	h := fnv.New64a()
	fmt.Fprint(h, parts...) //nolint:errcheck // a hash takes every write
	return rand.New(rand.NewPCG(115, h.Sum64()))
}

// stretches are the lists of n queries of D115 from an order: 20 stretches at
// random places, or for "near" the 20 of the order by topic whose neighbours
// share the most.
func (l lists) stretches(order string, n int) [][]int {
	var out [][]int
	if order == "near" {
		starts := make([]int, len(l.near)-n+1)
		shares := func(at int) (sum int) { // near[i] is what i and i+1 share
			for _, s := range l.near[at : at+n-1] {
				sum += s
			}
			return sum
		}
		for i := range starts {
			starts[i] = i
		}
		slices.SortStableFunc(starts, func(a, b int) int { return shares(b) - shares(a) })
		for _, at := range starts[:20] {
			out = append(out, l.orders["topic"][at:at+n])
		}
		return out
	}
	r := seed(l.name, order, n)
	for range 20 {
		at := r.IntN(len(l.orders[order]) - n + 1)
		out = append(out, l.orders[order][at:at+n])
	}
	return out
}

// answersOf are the answers of run s to the queries of a list, whole or broken as
// D115 has it.
func (l lists) answersOf(s, form string, list []int, often []int32, r *rand.Rand) [][]int32 {
	out := make([][]int32, len(list))
	for i, q := range list {
		switch form {
		case "whole":
			out[i] = l.top[s][q]
		case "random", "half random":
			out[i] = l.top[s][q]
			if form == "random" || i%2 == 0 {
				out[i] = nil
				for range 10 {
					out[i] = append(out[i], int32(r.IntN(l.number))) //nolint:gosec // far fewer documents
				}
			}
		case "same":
			out[i] = often
		case "one for 10":
			out[i] = l.top[s][list[i-i%10]]
		case "one for 2":
			out[i] = l.top[s][list[i-i%2]]
		}
	}
	return out
}

// TestMovedAnswers measures what D115 registers on a directory of runs of
// scripts/gate-unjudged.py or scripts/gate-products.py. It writes two files to
// results/gate-verdicts. moved-order-SET.tsv has the highest score by each way of
// lists in the right order. moved-SET.tsv has the scores of lists that changed,
// each as score:number of lists:
//
//	RL_MOVED=../retrieval-lab-data/unjudged/nfcorpus go test -run TestMovedAnswers -v ./cmd/gate
func TestMovedAnswers(t *testing.T) {
	dir := os.Getenv("RL_MOVED")
	if dir == "" {
		t.Skip("set RL_MOVED to a directory of runs to measure the check of D115")
	}
	l := readLists(t, dir)
	var mu sync.Mutex
	var wg sync.WaitGroup
	write := func(name, header string, rows map[string]string) {
		out := header + "\n"
		for _, key := range slices.Sorted(maps.Keys(rows)) {
			out += l.name + "\t" + key + "\t" + rows[key] + "\n"
		}
		if err := os.WriteFile(filepath.Join(verdictResults, name+l.name+".tsv"), []byte(out), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	pick := func(judged []docSet, list []int) []docSet {
		out := make([]docSet, len(list))
		for i, q := range list {
			out[i] = judged[q]
		}
		return out
	}

	type high struct {
		lists int
		best  [3]int
	}
	highest := map[string]high{}
	for _, s := range l.systems {
		held := map[int32]int{}
		for _, docs := range l.top[s] {
			for _, d := range docs {
				held[d]++
			}
		}
		often := slices.SortedFunc(maps.Keys(held), func(a, b int32) int { return cmp.Or(held[b]-held[a], int(a-b)) })[:10]
		for _, form := range []string{"whole", "random", "half random", "same", "one for 10", "one for 2"} {
			wg.Go(func() {
				for _, order := range []string{"sent", "alphabet", "topic", "near"} {
					for _, n := range []int{0, 30, 50} {
						queries := [][]int{l.orders[order]}
						if n > 0 {
							queries = l.stretches(order, n)
						} else if order == "near" {
							continue
						}
						for k, list := range queries {
							answers := l.answersOf(s, form, list, often, seed(l.name, s, form, order, n, k))
							for by, judged := range l.judged {
								best := movedScores(answers, pick(judged, list))
								key := fmt.Sprintf("%s\t%d\t%s\t%s", order, cmp.Or(n, len(list)), form, map[bool]string{true: "given", false: "top 10"}[by == "given"])
								mu.Lock()
								h := highest[key]
								h.lists++
								for w := range best {
									h.best[w] = max(h.best[w], best[w])
								}
								highest[key] = h
								mu.Unlock()
							}
						}
					}
				}
			})
		}
	}
	wg.Wait()
	rows := map[string]string{}
	for key, h := range highest {
		rows[key] = fmt.Sprintf("%d\t%d\t%d\t%d", h.lists, h.best[0], h.best[1], h.best[2])
	}
	write("moved-order-", "dataset\torder\tqueries\trun\tqrels\tlists\tA\tB\tC", rows)

	scores := map[string]*[3]map[int]int{}
	for _, order := range []string{"sent", "alphabet", "topic"} {
		for _, n := range []int{30, 50, 100} {
			for _, m := range []int{5, 10, 15, 20, 30, 40, 50, 80} {
				for _, width := range []int{1, 3, 10} {
					if m > n-5 || width > 1 && (m != 20 || n == 30) {
						continue
					}
					for k, s := range l.systems {
						wg.Go(func() {
							r := seed(l.name, order, n, m, width, s)
							for range 50 {
								all := l.orders[order]
								at := r.IntN(len(all) - n - width + 1)
								sent, put := all[at:at+n], all[at+n:at+n+width]
								a := r.IntN(n - m - width + 1)
								now := slices.Concat(sent[:a], sent[a+width:a+width+m], put, sent[a+width+m:])
								if r.IntN(2) == 1 {
									now = slices.Concat(sent[:a], put, sent[a:a+m], sent[a+m+width:])
								}
								next := l.systems[(k+1)%len(l.systems)]
								for name, c := range map[string]struct{ run, judged string }{"serving": {s, s}, "serving, given": {s, "given"}, "candidate": {next, s}} {
									best := movedScores(pickAnswers(l.top[c.run], sent), pick(l.judged[c.judged], now))
									key := fmt.Sprintf("%s\t%s\t%d\t%d\t%d", name, order, n, width, m)
									mu.Lock()
									if scores[key] == nil {
										scores[key] = &[3]map[int]int{{}, {}, {}}
									}
									for w, v := range best {
										scores[key][w][v]++
									}
									mu.Unlock()
								}
							}
						})
					}
				}
			}
		}
	}
	wg.Wait()
	rows = map[string]string{}
	for key, ways := range scores {
		var columns []string
		for _, counts := range ways {
			var of []string
			for _, v := range slices.Sorted(maps.Keys(counts)) {
				of = append(of, fmt.Sprintf("%d:%d", v, counts[v]))
			}
			columns = append(columns, strings.Join(of, ","))
		}
		rows[key] = strings.Join(columns, "\t")
	}
	write("moved-", "dataset\trun\torder\tqueries\tchanged\tmoved\tA\tB\tC", rows)
}

func pickAnswers(top [][]int32, list []int) [][]int32 {
	out := make([][]int32, len(list))
	for i, q := range list {
		out[i] = top[q]
	}
	return out
}

// fiveSets are the datasets of D100, on which D115 and D116 choose.
var fiveSets = []string{"scifact", "nfcorpus", "arguana", "scidocs", "fiqa"}

// table reads the lines of a file of results/gate-verdicts under its header.
func table(t *testing.T, name string) [][]string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(verdictResults, name))
	if err != nil {
		t.Fatal(err)
	}
	var out [][]string
	for line := range strings.Lines(strings.ReplaceAll(string(b), "\r\n", "\n")) {
		out = append(out, strings.Split(strings.TrimSuffix(line, "\n"), "\t"))
	}
	return out[1:]
}

// count reads a whole number of such a file.
func count(t *testing.T, text string) int {
	t.Helper()
	n, err := strconv.Atoi(text)
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// TestStatedMovedAnswers holds D115's table to the files.
func TestStatedMovedAnswers(t *testing.T) {
	doc := strings.ReplaceAll(string(document(t, "docs/DECISIONS.md")), "\r\n", "\n")
	for w, way := range []string{"A", "B", "C"} {
		whole, all, found, of, foundMany, ofMany := 0, 0, 0, 0, 0, 0
		for _, set := range fiveSets {
			for _, f := range table(t, "moved-order-"+set+".tsv") {
				all = max(all, count(t, f[6+w]))
				if f[3] == "whole" {
					whole = max(whole, count(t, f[6+w]))
				}
			}
		}
		limit := (3*all + 1) / 2
		for _, set := range fiveSets {
			for _, f := range table(t, "moved-"+set+".tsv") {
				if f[1] != "serving" || f[3] == "30" || f[4] != "1" {
					continue
				}
				for _, c := range strings.Split(f[6+w], ",") {
					score, lists, _ := strings.Cut(c, ":")
					n, hit := count(t, lists), 0
					if count(t, score) >= limit {
						hit = n
					}
					found, of = found+hit, of+n
					if count(t, f[5]) >= 20 {
						foundMany, ofMany = foundMany+hit, ofMany+n
					}
				}
			}
		}
		share := func(n, of int) float64 { return 100 * float64(n) / float64(of) }
		if row := fmt.Sprintf("  | %s | %d | %d | %d | %.1f%% | %.1f%% |\n", way, whole, all, limit, share(found, of), share(foundMany, ofMany)); !strings.Contains(doc, row) {
			t.Errorf("docs/DECISIONS.md does not say %q", row)
		}
	}
}
