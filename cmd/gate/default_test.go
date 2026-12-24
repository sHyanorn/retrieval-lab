package main

import (
	"bufio"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// anyLoss accepts any loss in the mean, to test the other rules.
var anyLoss = loss{text: "1", value: 1, given: true}

// results/gate-default.tsv, which scripts/gate-default.py writes, holds what
// the gate gives by default and with -max-drops 0 on every ordered pair of
// two systems of one dataset in results/rerank/perquery, and what its rule on
// the large drops gives on the pairs of rebuilds, with the counts of D082.
// With -max-drops 0 the verdict is gate-v0.1.0's on every pair: one large
// drop, or the upper end of its bootstrap interval below 0.
func TestDefaultRuleOnTheCommittedRuns(t *testing.T) {
	results := filepath.Join("..", "..", "results")
	scores := map[string][]eval.StageQuery{}
	system := func(dataset, name string) []eval.StageQuery {
		key := dataset + "." + name + ".tsv"
		if scores[key] == nil {
			f, err := os.Open(filepath.Join(results, "rerank", "perquery", key))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close() //nolint:errcheck // read-only
			if scores[key], err = eval.ReadStageQueries(f); err != nil {
				t.Fatal(err)
			}
		}
		return scores[key]
	}
	// The file is of gate-v0.2.0, which passed every candidate that did not fail.
	verdict := func(rep report) string { return map[bool]string{true: "pass", false: "fail"}[rep.Verdict != fail] }
	count := defaults()
	count.countRule, count.maxDrops = true, 0

	f, err := os.Open(filepath.Join(results, "gate-default.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	// By the kind and the side of the interval: the pairs, those that fail
	// with -max-drops 0 and by default, and those the rule on the drops alone
	// fails with each.
	got := map[string][5]int{}
	var wg sync.WaitGroup
	defer wg.Wait()
	sc := bufio.NewScanner(f)
	sc.Scan()
	for sc.Scan() {
		r := strings.Split(sc.Text(), "\t")
		kind, dataset, a, b, mean := r[0], r[2], r[3], r[4], r[9]
		var pairs []pair
		if kind == "rerank" {
			base, cand := system(dataset, a), system(dataset, b)
			for i, q := range base {
				if cand[i].QID != q.QID {
					t.Fatalf("%s: %s and %s hold different queries", dataset, a, b)
				}
				pairs = append(pairs, pair{q.QID, q.NDCG10, cand[i].NDCG10})
			}
		} else {
			// The file holds the pair's counts alone: as many queries that
			// fall from 1 to 0 and rise from 0 to 1, judged without the mean.
			for i, col := range []int{10, 11} {
				n, err := strconv.Atoi(r[col])
				if err != nil {
					t.Fatal(err)
				}
				for j := range n {
					pairs = append(pairs, pair{fmt.Sprint(i, j), float64(1 - i), float64(i)})
				}
			}
		}
		rules, old := defaults(), count
		if kind != "rerank" {
			rules.maxLoss, old.maxLoss = anyLoss, anyLoss
		}
		rep, repOld := compare(pairs, nil, nil, nil, nil, rules), compare(pairs, nil, nil, nil, nil, old)
		want := []string{strconv.Itoa(rep.WorseByDrop), strconv.Itoa(rep.BetterByDrop), fmt.Sprintf("%.3g", rep.SignTestP), verdict(repOld), verdict(rep)}
		if kind == "rerank" {
			side := "undecided"
			if rep.Interval[0] > 0 {
				side = "better"
			} else if rep.Interval[1] < 0 {
				side = "worse"
			}
			want = append([]string{strconv.Itoa(rep.Queries), fmt.Sprintf("%+.4f", rep.Change), fmt.Sprintf("%+.4f", rep.Interval[0]), fmt.Sprintf("%+.4f", rep.Interval[1]), side}, want...)
			// The bootstraps take most of the time, so they run at once.
			wg.Go(func() {
				v010 := rep.WorseByDrop == 0
				if v010 {
					base, cand := make([]float64, len(pairs)), make([]float64, len(pairs))
					for i, p := range pairs {
						base[i], cand[i] = p.Baseline, p.Candidate
					}
					_, hi := eval.PairedInterval(cand, base, 10000)
					v010 = hi >= 0
				}
				if (repOld.Verdict != fail) != v010 {
					t.Errorf("%s, %s to %s: -max-drops 0 gives %s, gate-v0.1.0 passes %v", dataset, a, b, repOld.Verdict, v010)
				}
			})
		}
		if line := strings.Join(r[len(r)-len(want):], " "); line != strings.Join(want, " ") {
			t.Errorf("%s %s, %s to %s: %s, want %s", kind, dataset, a, b, line, strings.Join(want, " "))
		}
		c := got[kind+" "+mean]
		for i, hit := range []bool{true, repOld.Verdict == fail, rep.Verdict == fail, rep.WorseByDrop > 0, rep.SignTestP <= level} {
			if hit {
				c[i]++
			}
		}
		got[kind+" "+mean] = c
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if want := map[string][5]int{"rerank better": {180, 109, 1, 109, 1}, "rerank undecided": {66, 37, 3, 37, 3}, "rerank worse": {180, 180, 180, 142, 85},
		"hnsw -": {96, 96, 3, 96, 3}, "rrf -": {96, 96, 2, 96, 2}}; !maps.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}
