package main

import (
	"cmp"
	"fmt"
	"hash/fnv"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

var groupResults = filepath.Join("..", "..", "results", "gate-groups")

// groupData is a dataset of D085's measurement: the queries' IDs in ID order,
// the scores of the systems of results/rerank/perquery, of BM25 flat, rounded
// and with another query's results, and the queries in each class of the two
// sets, natural and trial.
type groupData struct {
	name                 string
	qids                 []string
	systems              []string
	scores               map[string][]float64
	flat, rounded, other []float64
	sets                 map[string]map[string][]bool
}

func readGroupData(t *testing.T) []*groupData {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(groupResults, "queries.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	var all []*groupData
	for i, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
		f := strings.Split(line, "\t")
		if len(f) != 7 {
			t.Fatalf("queries.tsv line %d: %d fields", i+2, len(f))
		}
		if len(all) == 0 || all[len(all)-1].name != f[0] {
			all = append(all, &groupData{name: f[0], scores: map[string][]float64{}, sets: map[string]map[string][]bool{}})
		}
		d := all[len(all)-1]
		d.qids = append(d.qids, f[1])
		for j, set := range []string{"natural", "trial"} {
			for _, class := range strings.Split(f[2+j], ",") {
				if class == "-" {
					continue
				}
				if d.sets[set] == nil {
					d.sets[set] = map[string][]bool{}
				}
				in := d.sets[set][class]
				d.sets[set][class] = append(append(in, make([]bool, len(d.qids)-1-len(in))...), true)
			}
		}
		for j, s := range []*[]float64{&d.flat, &d.rounded, &d.other} {
			if f[4+j] != "-" {
				v, err := strconv.ParseFloat(f[4+j], 64)
				if err != nil {
					t.Fatal(err)
				}
				*s = append(*s, v)
			}
		}
	}
	for _, d := range all {
		for _, set := range d.sets {
			for class, in := range set {
				set[class] = append(in, make([]bool, len(d.qids)-len(in))...)
			}
		}
		empty := map[string][]int{}
		paths, err := filepath.Glob(filepath.Join("..", "..", "results", "rerank", "perquery", d.name+".*.tsv"))
		if err != nil {
			t.Fatal(err)
		}
		for _, path := range paths {
			f, err := os.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			qs, err := eval.ReadStageQueries(f)
			f.Close() //nolint:errcheck // read-only
			if err != nil || len(qs) != len(d.qids) {
				t.Fatalf("%s: %d queries, want %d; %v", path, len(qs), len(d.qids), err)
			}
			name := strings.TrimSuffix(strings.TrimPrefix(filepath.Base(path), d.name+"."), ".tsv")
			d.systems = append(d.systems, name)
			for i, q := range qs {
				if q.QID != d.qids[i] {
					t.Fatalf("%s: query %s, want %s", path, q.QID, d.qids[i])
				}
				d.scores[name] = append(d.scores[name], q.NDCG10)
				// A query for which the first stage found nothing gave the
				// reranker no pair, and so no token.
				if strings.HasSuffix(name, ".minilm-k100") && q.Tokens == 0 {
					first, _, _ := strings.Cut(name, ".")
					empty[first] = append(empty[first], i)
				}
			}
		}
		for _, name := range d.systems {
			first, _, _ := strings.Cut(name, ".")
			for _, i := range empty[first] {
				d.scores[name][i] = nothing
			}
		}
	}
	return all
}

// outcome is what the gate says of one draw: whether the whole fails, whether
// a group does, whether the broken class's own group does, and whether a group
// would without the condition on its size.
type outcome struct{ whole, group, own, unsized bool }

// nothing is the score of a query for which a system found nothing: 0, with a
// sign that tells it from the 0 of a query whose results are not relevant.
var nothing = math.Copysign(0, -1)

// judgeScores compares two scores of each place of a draw, with the places in
// each group, as the command compares two runs, whose candidate's lacks the
// queries for which it found nothing. For Recall these are lost like any other.
func judgeScores(base, cand []float64, groups map[string][]string, opt options) report {
	pairs, lacks := make([]pair, len(base)), []string{}
	for i := range base {
		pairs[i] = pair{drawIDs[i], base[i], cand[i]}
		if cand[i] == 0 && math.Signbit(cand[i]) && opt.metric == "" {
			lacks = append(lacks, drawIDs[i])
		}
	}
	return compare(pairs, groups, nil, lacks, nil, opt)
}

// drawIDs are query IDs in ID order for the places of a draw.
var drawIDs = func() []string {
	ids := make([]string, 20000)
	for i := range ids {
		ids[i] = fmt.Sprintf("%05d", i)
	}
	return ids
}()

// judged compares the two scores of each place of a draw by the gate's default
// rules, with the places in each group.
func judged(base, cand []float64, groups map[string][]string, broken string) outcome {
	pairs := make([]pair, len(base))
	for i := range base {
		pairs[i] = pair{drawIDs[i], base[i], cand[i]}
	}
	rep := compare(pairs, groups, nil, nil, nil, defaults())
	var o outcome
	for _, f := range rep.Failures {
		o.whole = o.whole || !strings.HasPrefix(f, "group ")
	}
	for _, g := range rep.Groups {
		o.group = o.group || !g.Pass
		o.own = o.own || g.Name == broken && !g.Pass
		o.unsized = o.unsized || len(g.failures(level/float64(len(rep.Groups)), nil, defaults())) > 0
	}
	return o
}

// tally counts the draws of a line of results/gate-groups/rates.tsv.
type tally struct{ draws, whole, alone, either, own, unsized int }

func (t *tally) add(o outcome) {
	t.draws++
	for n, hit := range map[*int]bool{&t.whole: o.whole, &t.alone: o.group && !o.whole, &t.either: o.whole || o.group, &t.own: o.own, &t.unsized: o.unsized && !o.whole} {
		if hit {
			*n++
		}
	}
}

// found is the bin of the number of the broken class's queries in a draw that
// score above 0 in the serving run.
func found(n int) string {
	bins := []struct {
		from int
		name string
	}{{50, "50+"}, {20, "20-49"}, {12, "12-19"}, {8, "08-11"}, {5, "05-07"}, {1, "01-04"}, {0, "00"}}
	return bins[slices.IndexFunc(bins, func(b struct {
		from int
		name string
	}) bool {
		return n >= b.from
	})].name
}

// members are the places of a draw idx, or of every query without one, in each
// class of the set that has some.
func members(set map[string][]bool, idx []int) map[string][]string {
	groups := map[string][]string{}
	for class, in := range set {
		for place, q := range idx {
			if in[q] {
				groups[class] = append(groups[class], drawIDs[place])
			}
		}
	}
	return groups
}

// TestGroupPairs judges the 426 ordered pairs of D082 with the natural groups
// and requires results/gate-groups/pairs.tsv to hold each: the side of the
// interval on which the second run lies, whether the whole fails it, and the
// groups that do. With RL_GROUP_RATES set it writes the file.
func TestGroupPairs(t *testing.T) {
	lines := []string{"dataset\tbaseline\tcandidate\tmean\twhole\tgroups"}
	counts := map[string][3]int{}
	for _, d := range readGroupData(t) {
		all := make([]int, len(d.qids))
		for i := range all {
			all[i] = i
		}
		groups := members(d.sets["natural"], all)
		for _, a := range d.systems {
			for _, b := range d.systems {
				if a == b {
					continue
				}
				pairs := make([]pair, len(all))
				for i := range all {
					pairs[i] = pair{drawIDs[i], d.scores[a][i], d.scores[b][i]}
				}
				rep := compare(pairs, groups, nil, nil, nil, defaults())
				whole := compare(pairs, nil, nil, nil, nil, defaults()).Verdict == fail
				var failed []string
				for _, g := range rep.Groups {
					if !g.Pass {
						failed = append(failed, g.Name)
					}
				}
				side, c := sideOf(rep.summary), counts[sideOf(rep.summary)]
				c[0]++
				if whole {
					c[1]++
				} else if rep.Verdict == fail {
					c[2]++
				}
				counts[side] = c
				lines = append(lines, strings.Join([]string{d.name, a, b, side, map[bool]string{true: "fail", false: "pass"}[whole], cmp.Or(strings.Join(failed, ","), "-")}, "\t"))
			}
		}
	}
	for _, side := range slices.Sorted(maps.Keys(counts)) {
		t.Logf("%s: %d pairs, %d fail on the whole, %d on a group alone", side, counts[side][0], counts[side][1], counts[side][2])
	}
	committed(t, "pairs.tsv", lines)
}

// sideOf is better when the interval of the change lies above 0, worse when it
// lies below, else undecided.
func sideOf(s summary) string {
	switch {
	case s.Interval[0] > 0:
		return "better"
	case s.Interval[1] < 0:
		return "worse"
	}
	return "undecided"
}

// committed requires the file name of results/gate-groups to hold the lines,
// or writes it with RL_GROUP_RATES set.
func committed(t *testing.T, name string, lines []string) {
	t.Helper()
	path, want := filepath.Join(groupResults, name), strings.Join(lines, "\n")+"\n"
	if os.Getenv("RL_GROUP_RATES") != "" {
		if err := os.WriteFile(path, []byte(want), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.ReplaceAll(string(got), "\r\n", "\n") != want {
		t.Errorf("%s differs from what the gate gives", path)
	}
}

// TestGroupRates measures what D085 registers and writes it to
// results/gate-groups/rates.tsv: how often the gate fails a candidate that
// breaks a class of queries, one that is better, one of equal quality and one
// with rounded scores, by the whole's rules, by a group's alone and by either.
// Beyond what D085 registers, it breaks half and a third of a class, rounded up
// and chosen at random in each draw, while the rest of it and the others get
// better.
// It takes some minutes, so it runs only with RL_GROUP_RATES set:
//
//	RL_GROUP_RATES=1 go test -run 'TestGroupRates|TestGroupPairs' -v -timeout 60m ./cmd/gate
func TestGroupRates(t *testing.T) {
	if os.Getenv("RL_GROUP_RATES") == "" {
		t.Skip("set RL_GROUP_RATES to measure the rates of D085")
	}
	const draws = 200
	counts := map[string]*tally{}
	var mu sync.Mutex
	var wg sync.WaitGroup
	slots := make(chan bool, runtime.NumCPU())
	// cell runs f for the draws of one cell on its own random numbers, which
	// its key seeds, and adds the outcome of each to the line f names.
	cell := func(key string, f func(r *rand.Rand) (string, outcome)) {
		slots <- true
		wg.Go(func() {
			defer func() { <-slots }()
			h := fnv.New64a()
			h.Write([]byte(key))
			r := rand.New(rand.NewPCG(85, h.Sum64()))
			local := map[string]*tally{}
			for range draws {
				line, o := f(r)
				if local[line] == nil {
					local[line] = &tally{}
				}
				local[line].add(o)
			}
			mu.Lock()
			defer mu.Unlock()
			for line, c := range local {
				s := cmp.Or(counts[line], &tally{})
				counts[line] = &tally{s.draws + c.draws, s.whole + c.whole, s.alone + c.alone, s.either + c.either, s.own + c.own, s.unsized + c.unsized}
			}
		})
	}
	draw := func(r *rand.Rand, n, of int) []int {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = r.IntN(of)
		}
		return idx
	}
	at := func(s []float64, idx []int) []float64 {
		out := make([]float64, len(idx))
		for i, q := range idx {
			out[i] = s[q]
		}
		return out
	}
	random := func(r *rand.Rand, n, k int) map[string][]string {
		groups := map[string][]string{}
		for i := range n {
			g := strconv.Itoa(r.IntN(k))
			groups[g] = append(groups[g], drawIDs[i])
		}
		return groups
	}

	for _, d := range readGroupData(t) {
		all := len(d.qids)
		sizes := map[string]int{"50": 50, "all": all}
		if all >= 200 {
			sizes["200"] = 200
		}
		type rest struct{ kind, a, b string }
		var better, every []rest
		same := []rest{}
		for i, a := range d.systems {
			same = append(same, rest{"unchanged", a, a})
			for j, b := range d.systems {
				if a == b {
					continue
				}
				pairs := make([]pair, all)
				for q := range pairs {
					pairs[q] = pair{drawIDs[q], d.scores[a][q], d.scores[b][q]}
				}
				if sideOf(summarize(pairs, 0.5, level)) == "better" {
					better = append(better, rest{"better", a, b})
				}
				if i < j {
					every = append(every, rest{"equal", a, b})
				}
			}
		}
		// grouped runs one cell for each kind of groups that a candidate
		// without a broken class is judged with.
		grouped := func(kind, key string, natural bool, f func(r *rand.Rand) (idx []int, base, cand []float64)) {
			kinds := map[string]func(r *rand.Rand, idx []int) map[string][]string{
				"random-4":  func(r *rand.Rand, idx []int) map[string][]string { return random(r, len(idx), 4) },
				"random-10": func(r *rand.Rand, idx []int) map[string][]string { return random(r, len(idx), 10) },
			}
			if natural {
				for set, classes := range d.sets {
					kinds[set] = func(_ *rand.Rand, idx []int) map[string][]string { return members(classes, idx) }
				}
			}
			for name, groups := range kinds {
				cell(kind+" "+d.name+" "+name+" "+key, func(r *rand.Rand) (string, outcome) {
					idx, base, cand := f(r)
					n, _, _ := strings.Cut(key, " ")
					return strings.Join([]string{kind, name, d.name, "-", "-", n, "-"}, "\t"), judged(base, cand, groups(r, idx), "")
				})
			}
		}
		whole := make([]int, all)
		for i := range whole {
			whole[i] = i
		}
		for _, p := range better {
			grouped("better", "undrawn "+p.a+" "+p.b, false, func(*rand.Rand) ([]int, []float64, []float64) {
				return whole, d.scores[p.a], d.scores[p.b]
			})
		}
		for size, n := range sizes {
			for _, p := range better {
				grouped("better", size+" "+p.a+" "+p.b, false, func(r *rand.Rand) ([]int, []float64, []float64) {
					idx := draw(r, n, all)
					return idx, at(d.scores[p.a], idx), at(d.scores[p.b], idx)
				})
			}
			for _, p := range every {
				grouped("equal", size+" "+p.a+" "+p.b, true, func(r *rand.Rand) ([]int, []float64, []float64) {
					idx := draw(r, n, all)
					base, cand := at(d.scores[p.a], idx), at(d.scores[p.b], idx)
					for i := range base {
						if r.IntN(2) == 0 {
							base[i], cand[i] = cand[i], base[i]
						}
					}
					return idx, base, cand
				})
			}
			if d.flat == nil {
				continue
			}
			grouped("rounded", size, true, func(r *rand.Rand) ([]int, []float64, []float64) {
				idx := draw(r, n, all)
				return idx, at(d.flat, idx), at(d.rounded, idx)
			})
			for set, classes := range d.sets {
				for class, in := range classes {
					var queries []int
					for q := range in {
						if in[q] {
							queries = append(queries, q)
						}
					}
					for _, p := range slices.Concat(better, same) {
						for part, of := range map[string]int{"broken": 1, "half-broken": 2, "third-broken": 3} {
							if of > 1 && p.kind != "better" {
								continue
							}
							cell(strings.Join([]string{part, d.name, set, class, size, p.kind, p.a, p.b}, " "), func(r *rand.Rand) (string, outcome) {
								broken := in
								if of > 1 {
									broken = make([]bool, all)
									for _, i := range r.Perm(len(queries))[:(len(queries)+of-1)/of] {
										broken[queries[i]] = true
									}
								}
								idx := draw(r, n, all)
								base, cand, hit := at(d.scores[p.a], idx), at(d.scores[p.b], idx), 0
								for i, q := range idx {
									if broken[q] {
										cand[i] = d.other[q]
									}
									if in[q] && base[i] > 0 {
										hit++
									}
								}
								return strings.Join([]string{part, set, d.name, class, p.kind, size, found(hit)}, "\t"), judged(base, cand, members(classes, idx), class)
							})
						}
					}
				}
			}
		}
	}
	wg.Wait()
	lines := []string{"candidate\tgroups\tdataset\tclass\trest\tqueries\tfound_before\tdraws\twhole\tgroup_alone\teither\town_group\tgroup_alone_without_size"}
	for _, line := range slices.Sorted(maps.Keys(counts)) {
		c := counts[line]
		lines = append(lines, fmt.Sprintf("%s\t%d\t%d\t%d\t%d\t%d\t%d", line, c.draws, c.whole, c.alone, c.either, c.own, c.unsized))
	}
	committed(t, "rates.tsv", lines)
}

// The interval's level is about its own where gains and losses are lopsided
// (D085). From ArguAna's multifield-keepself to multifield every change is a
// gain. Shifted to a mean of 0 they are many small losses and few large gains,
// and the interval of one of 4 groups, 2.5% shared over them, lies below 0 in
// 23% of 4,000 draws at 12 queries a group and in 7% at 50.
func TestIntervalOnLopsidedChanges(t *testing.T) {
	data := readGroupData(t)
	d := data[slices.IndexFunc(data, func(d *groupData) bool { return d.name == "arguana" })]
	base, cand, mean := d.scores["multifield-keepself"], d.scores["multifield"], 0.0
	for i := range base {
		mean += (cand[i] - base[i]) / float64(len(base))
	}
	for size, want := range map[int]int{12: 929, 25: 424, 50: 274} {
		r, failed := rand.New(rand.NewPCG(85, 85)), 0
		for range 4000 {
			below := false
			for range 4 {
				pairs := make([]pair, size)
				for i := range pairs {
					q := r.IntN(len(base))
					pairs[i] = pair{drawIDs[i], 0, cand[q] - base[q] - mean}
				}
				below = below || summarize(pairs, 0.5, level/4).Interval[1] < 0
			}
			if below {
				failed++
			}
		}
		if failed != want {
			t.Errorf("4 groups of %d: %d of 4000 draws, want %d", size, failed, want)
		}
	}
}

// The counts of D085's table are those of results/gate-groups/rates.tsv: the
// draws, those that the whole fails, those that a group alone fails and those
// that either does. A broken class counts by the number of its queries in the
// draw that scored above 0 in the serving run. Every kind of draw is within
// the limit that D085 registers for a group alone, and where 20 or more such
// queries break and the rest is better, at least 95% fail. The table of
// docs/GATE.md gives the shares of the broken classes, whole, half and a third.
func TestStatedGroupRates(t *testing.T) {
	b, err := os.ReadFile(filepath.Join(groupResults, "rates.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")
	column := map[string]int{}
	for i, name := range strings.Split(lines[0], "\t") {
		column[name] = i
	}
	got, onNQ := map[string][4]int{}, map[string][4]int{}
	for _, line := range lines[1:] {
		f := strings.Split(line, "\t")
		at := func(name string) string { return f[column[name]] }
		key := strings.Join([]string{at("candidate"), at("queries"), at("groups")}, " ")
		if strings.HasSuffix(at("candidate"), "broken") {
			key = strings.Join([]string{at("candidate"), at("rest"), at("found_before")}, " ")
		}
		keys := []string{key}
		if at("found_before") == "20-49" || at("found_before") == "50+" {
			keys = append(keys, at("candidate")+" "+at("rest")+" 20+")
		}
		var c [4]int
		for i, name := range []string{"draws", "whole", "group_alone", "either"} {
			if c[i], err = strconv.Atoi(at(name)); err != nil {
				t.Fatal(err)
			}
		}
		for _, key := range keys {
			sum := got[key]
			for i := range sum {
				sum[i] += c[i]
			}
			got[key] = sum
		}
		if at("dataset") == "nq" {
			onNQ[key] = c
		}
	}
	for key, want := range map[string][4]int{
		"broken better 01-04": {52747, 297, 620, 917}, "broken better 05-07": {32670, 3991, 9773, 13764}, "broken better 08-11": {39445, 17509, 21400, 38909},
		"broken better 12-19": {53353, 37943, 15410, 53353}, "broken better 20+": {237116, 195823, 41293, 237116}, "broken unchanged 20+": {78916, 78916, 0, 78916},
		"half-broken better 12-19": {53168, 16931, 11166, 28097}, "half-broken better 20+": {237260, 145732, 55959, 201691},
		"third-broken better 12-19": {53222, 7406, 4402, 11808}, "third-broken better 20+": {237143, 104143, 47922, 152065},
		"better undrawn random-4": {36000, 200, 1, 201}, "better undrawn random-10": {36000, 200, 1, 201}, "better 200 random-4": {32400, 18, 30, 48},
		"equal all random-4": {42600, 1334, 766, 2100}, "rounded all natural": {1200, 309, 22, 331},
	} {
		if got[key] != want {
			t.Errorf("%s: %v, want %v", key, got[key], want)
		}
	}
	if c, want := onNQ["equal all random-10"], [4]int{5600, 0, 158, 0}; c[0] != want[0] || c[2] != want[2] {
		t.Errorf("NQ, equal: %v, want %v draws and groups alone", c, want)
	}
	doc := string(document(t, "docs/GATE.md"))
	for bin, name := range map[string]string{"01-04": "1 to 4", "05-07": "5 to 7", "08-11": "8 to 11", "12-19": "12 to 19", "20-49": "20 to 49", "50+": "50 or more"} {
		row := "| " + name + " |"
		for _, part := range []string{"broken", "half-broken", "third-broken"} {
			c := got[part+" better "+bin]
			row += fmt.Sprintf(" %.0f%%, with it %.0f%% |", 100*float64(c[1])/float64(c[0]), 100*float64(c[3])/float64(c[0]))
		}
		if !strings.Contains(doc, row) {
			t.Errorf("docs/GATE.md has no row %q", row)
		}
	}
	if c := got["broken better 20+"]; float64(c[3]) < 0.95*float64(c[0]) {
		t.Errorf("%d of %d broken classes fail, below 95%%", c[3], c[0])
	}
	// The limits, and the cell that D085 names as the worst of its kind.
	worst := map[string]string{}
	for key, c := range got {
		kind, limit := strings.Fields(key)[0], 0.025
		switch {
		case strings.HasSuffix(kind, "broken"):
			continue
		case kind == "equal":
			limit = 0.05
		case strings.HasPrefix(key, "better undrawn"):
			kind, limit = "undrawn", 1./180
		}
		if share := float64(c[2]) / float64(c[0]); share > limit {
			t.Errorf("%s: a group alone fails %d of %d, above %g", key, c[2], c[0], limit)
		}
		if w, ok := got[worst[kind]]; !ok || c[2]*w[0] > w[2]*c[0] {
			worst[kind] = key
		}
	}
	delete(worst, "undrawn")
	if want := map[string]string{"better": "better 200 random-4", "equal": "equal all random-4", "rounded": "rounded all natural"}; !maps.Equal(worst, want) {
		t.Errorf("the worst cells are %v, want %v", worst, want)
	}
}
