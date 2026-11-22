package main

import (
	"math"
	"math/big"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/study"
)

// mem builds results in memory: each cell's runs hold the nDCG@10 given,
// and each confirmatory build's grid has its recall at the ef given.
type mem struct{ r *results }

func newMem() mem {
	return mem{&results{cells: map[string]map[string]*cell{}, grid: map[gridKey][]study.Point{}}}
}

func (m mem) cell(model, ds string, qids []string, runs map[string][]float64) {
	if m.r.cells[ds] == nil {
		m.r.cells[ds] = map[string]*cell{}
	}
	c := &cell{qids: qids, runs: map[string][]row{}}
	for run, v := range runs {
		_, ef, cut := strings.Cut(run, "/ef")
		deep := !cut || ef >= "100" && len(ef) >= 3
		for _, x := range v {
			c.runs[run] = append(c.runs[run], row{ndcg: x, recall100: x, deep: deep})
		}
	}
	m.r.cells[ds][model] = c
}

func (m mem) recall(model, ds string, b build, recall map[int]string) {
	for ef, rec := range recall {
		r, _ := new(big.Rat).SetString(rec)
		m.r.grid[gridKey{model, ds, b}] = append(m.r.grid[gridKey{model, ds, b}], study.Point{EF: ef, Recall: r})
	}
}

func TestLossAveragesBuilds(t *testing.T) {
	m := newMem()
	runs := map[string][]float64{"exact": {0.5, 0.6}}
	for s := 1; s <= 4; s++ {
		runs[confirmatory(s).run(40)] = []float64{0.5 - 0.01*float64(s), 0.6}
		// At recall 0.9 seed s is read at ef 10 + s, where it loses s/100
		// on the second query.
		ef := 10 + s
		runs[confirmatory(s).run(ef)] = []float64{0.5, 0.6 - 0.01*float64(s)}
		m.recall("a", "scifact", confirmatory(s), map[int]string{ef: "0.9", ef - 1: "0.89", ef + 1: "0.92"})
	}
	m.cell("a", "scifact", []string{"q1", "q2"}, runs)
	loss, err := m.r.loss([]string{"a"}, []string{"scifact"}, atEF(40))
	if err != nil {
		t.Fatal(err)
	}
	if got := []float64{loss[0][0][0], loss[0][1][0]}; math.Abs(got[0]-0.025) > 1e-12 || got[1] != 0 {
		t.Fatalf("loss at ef 40 = %v, want [0.025 0]", got)
	}
	loss, err = m.r.loss([]string{"a"}, []string{"scifact"}, atRecall("0.90", false))
	if err != nil {
		t.Fatal(err)
	}
	// Each build at its own ef: seed 1's ef for all would give 0.01.
	if got := loss[0][1][0]; math.Abs(got-0.025) > 1e-12 {
		t.Fatalf("loss at recall 0.90 = %v, want 0.025, each build at its own ef", got)
	}
	approx, err := m.r.approx([]string{"a"}, []string{"scifact"}, atRecall("0.90", false))
	if err != nil {
		t.Fatal(err)
	}
	if got := approx[0][1][0]; math.Abs(got-0.575) > 1e-12 {
		t.Fatalf("approx at recall 0.90 = %v, want 0.575", got)
	}
}

func TestStrataRejects(t *testing.T) {
	m := newMem()
	runs := func() map[string][]float64 {
		r := map[string][]float64{"exact": {0.5, 0.6}}
		for s := 1; s <= 4; s++ {
			r[confirmatory(s).run(40)] = []float64{0.4, 0.5}
			r[confirmatory(s).run(10)] = []float64{0.4, 0.5}
		}
		return r
	}
	m.cell("a", "scifact", []string{"q1", "q2"}, runs())
	m.cell("b", "scifact", []string{"q1", "q3"}, runs())
	short := runs()
	delete(short, confirmatory(3).run(40))
	m.cell("c", "scifact", []string{"q1", "q2"}, short)
	for _, c := range []struct {
		models []string
		p      point
		want   string
	}{
		{[]string{"a", "b"}, atEF(40), "qids of b"},
		{[]string{"a", "c"}, atEF(40), "run m16-efc200-s3/ef40 not stored"},
		{[]string{"a", "d"}, atEF(40), "d on scifact: not stored"},
	} {
		if _, err := m.r.loss(c.models, []string{"scifact"}, c.p); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("loss(%v): %v; want an error naming %q", c.models, err, c.want)
		}
	}
	if _, err := m.r.recall100("a", "scifact", confirmatory(1).run(10)); err == nil || !strings.Contains(err.Error(), "10 hits") {
		t.Errorf("recall100 at ef 10: %v; want an error on depth", err)
	}
	if _, err := m.r.recall100("a", "scifact", "exact"); err != nil {
		t.Errorf("recall100 of the exact run: %v", err)
	}
}

// TestReadingSets checks the rule on NQ as tables applies it: the models
// stored on each dataset are the models encoded there.
func TestReadingSets(t *testing.T) {
	models := []string{"m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"}
	setup := func(onNQ int) *results {
		m := newMem()
		for _, ds := range study.ConfirmatoryDatasets {
			for i, model := range models {
				if ds != "nq" || i < onNQ {
					m.cell(model, ds, []string{"q"}, map[string][]float64{"exact": {0}})
				}
			}
		}
		return m.r
	}
	cases := []struct {
		onNQ    int
		failed  []string
		tier1   bool
		nq      bool
		cmodels int
	}{
		{onNQ: 6, nq: true, cmodels: 6},
		{onNQ: 8, nq: true, cmodels: 8},
		{onNQ: 5, nq: false, cmodels: 8},
		{onNQ: 6, failed: []string{"m1"}, nq: false, cmodels: 7},
		{onNQ: 7, failed: []string{"m8"}, nq: true, cmodels: 7},
		{onNQ: 8, tier1: true, nq: false, cmodels: 8},
	}
	for _, c := range cases {
		s := setup(c.onNQ).readingSets(c.failed, c.tier1)
		if slices.Contains(s.cdatasets, "nq") != c.nq || len(s.cmodels) != c.cmodels {
			t.Errorf("%d on NQ, failed %v, tier 1 %v: models %v, datasets %v", c.onNQ, c.failed, c.tier1, s.cmodels, s.cdatasets)
		}
		if len(c.failed) > 0 && slices.Contains(s.models, c.failed[0]) {
			t.Errorf("failed model %s still read", c.failed[0])
		}
	}
}

func TestReadCellRejects(t *testing.T) {
	dir := t.TempDir()
	for _, c := range []struct{ name, body, want string }{
		{"header", "run\tqid\n", "header"},
		{"no exact", storeHeader + "\nm16-efc200-s1/ef40\tq1\t0.5\t-\t0\t1\t10\t-\t-\n", "no exact"},
		{"qids", storeHeader + "\nexact\tq1\t0.5\t0.5\t0\t0\t0\t0\t0\nexact\tq2\t0.5\t0.5\t0\t0\t0\t0\t0\n" +
			"rrf-exact\tq2\t0.5\t0.5\t0\t0\t0\t0\t0\nrrf-exact\tq1\t0.5\t0.5\t0\t0\t0\t0\t0\n", "qids of rrf-exact"},
	} {
		path := filepath.Join(dir, c.name+".tsv.gz")
		writeGz(t, path, c.body)
		if _, err := readCell(path); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v; want an error naming %q", c.name, err, c.want)
		}
	}
}

// TestTables runs collect and tables on synthetic measures of three models
// on the six small datasets and TREC-COVID: NQ is not stored, so it
// leaves the confirmatory set.
func TestTables(t *testing.T) {
	in, out := t.TempDir(), t.TempDir()
	for i, model := range []string{"bge-base-en-v1.5", "e5-base-v2", "gte-base"} {
		for _, ds := range []string{"scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "quora", "trec-covid"} {
			synth{queries: 8, loss: 0.002 * float64(i+1), m8m32: i == 0, anchor: i == 0}.write(t, filepath.Join(in, model, ds))
		}
	}
	if err := collect(in, out, maxFile); err != nil {
		t.Fatal(err)
	}
	doc := filepath.Join(t.TempDir(), "STUDY.md")
	start := "# Study\n\n<!-- summary -->\nnot yet\n<!-- /summary -->\n\n<!-- confirmatory -->\nnot yet\n<!-- /confirmatory -->\n\n<!-- exploratory -->\nnot yet\n<!-- /exploratory -->\n"
	if err := os.WriteFile(doc, []byte(start), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tables(out, doc, nil, false); err != nil {
		t.Fatal(err)
	}
	first := readFile(t, doc)
	for _, want := range []string{
		"Confirmatory datasets (6): scifact, nfcorpus, arguana, scidocs, fiqa, quora.",
		"## Summary", "- H1, at ef 40 over 6 datasets:", "- H5, fusion with BM25 by RRF at ef 100:", "## Reading the tables",
		" minus ", "| n/a |", "| not run |", "| none |", "| not run | not run |",
		"| H1 |", "| H2 |", "| H3 |", "| H4 |", "| H5 |",
		"| recall 0.80, closest |", "Labels per dataset at recall 0.95", "| trec-covid |",
		"Normalize fusion", "| bge-base-en-v1.5 | quora |",
	} {
		if !strings.Contains(first, want) {
			t.Errorf("tables output lacks %q", want)
		}
	}
	if strings.Contains(first, "not yet") {
		t.Error("the markers' old content is kept")
	}
	if strings.ContainsAny(first, "–—") {
		t.Error("the readings hold an en or em dash")
	}
	if err := tables(out, doc, nil, false); err != nil {
		t.Fatal(err)
	}
	if again := readFile(t, doc); again != first {
		t.Error("a second run of tables writes something else")
	}
	if err := tables(out, doc, []string{"e5-base-v2", "gte-base"}, false); err == nil {
		t.Error("want an error with one confirmatory model left")
	}
	if err := tables(out, doc, []string{"gte"}, false); err == nil || !strings.Contains(err.Error(), "not stored") {
		t.Errorf("a failed model that is not stored: %v; want an error", err)
	}
	err := run([]string{"tables", "-results", out, "-doc", doc, "-failed", "bge-base-en-v1.5, gte-base"})
	if err == nil || !strings.Contains(err.Error(), "nothing to compare") {
		t.Errorf("-failed with a space: %v; want two models left out and one left to compare", err)
	}
}

func TestSummary(t *testing.T) {
	pairs := func(diff ...float64) []study.Pair {
		var ps []study.Pair
		for i, d := range diff {
			ps = append(ps, study.Pair{I: 0, J: i + 1, Diff: d, Reject: i < 2})
		}
		return ps
	}
	rp := &reporter{s: sets{cmodels: []string{"a", "b", "c"}, cdatasets: []string{"d1", "d2", "d3"}}}
	h1 := &study.Comparison{Means: []float64{0.004, 0.0193, 0.01}, Pairs: pairs(-0.0153, 0.001, 0.02)}
	at95 := func(h2 study.H2Result) opResult {
		return opResult{
			datasets: []string{"d1", "d2", "d3"},
			cmp:      &study.Comparison{Means: []float64{0.0101, 0.012, 0.011}, Pairs: pairs(0.001, 0.001, 0.001), RangeBound: 0.0047},
			h2:       &h2,
			h3:       &study.H3Result{Verdict: study.Supported, Exact: pairs(1, 1, 1), Ordered: 3, Reversed: 1, Unordered: 2, Tau: 0.93},
		}
	}
	h4 := study.H4Result{Verdict: study.NotSupported, Cells: make([]study.H4Cell, 4),
		Ranges: []float64{0.001, 0.005, 0.0203, 0.0049}, Ranges40: []float64{0.0119, 0.001, 0.002, 0.003}}
	h5 := study.H5Result{Verdict: study.NotSupported, LD: 0.0255, LF: 0.0193, Phi: 0.24, PhiLo: 0.16, PhiHi: 0.33}

	got := rp.summary(h1, at95(study.H2Result{Verdict: study.Supported, Reading: study.ReadingRemoved}), h4, h5)
	for _, want := range []string{
		"- H1, at ef 40 over 3 datasets: supported. The models' averaged losses run from 0.0040 to 0.0193, and the test rejects 2 of 3 pairs, 1 of them with |Ē| above δ.",
		"- H2, at recall 0.95 over the 3 datasets of S_0.95: supported. The test rejects 2 of 3 pairs, the upper end of R̄'s 90% interval is 0.0047, and the models' averaged losses run from 0.0101 to 0.0120. H1's label over S_0.95 is apart and some L̄ lies outside (−δ, δ): on these datasets the dependence on the model at equal ef does not survive matching the models on neighbour recall, at the resolution δ.",
		"- H3, on the same datasets: supported. Exact search orders 3 of 3 pairs; of those, HNSW reverses 1 and leaves 2 unordered. τ-b between the two orders is 0.93.",
		"- H4, at the recall 0.95 setting: not supported. In 2 of 4 cells with seed 1 matched, the mean nDCG@10 of the four builds spans δ or more at seed 1's ef, by up to 0.0203; at ef 40 it does in 1 of 4, by up to 0.0119. The range of four builds understates the spread of all possible builds.",
		"- H5, fusion with BM25 by RRF at ef 100: not supported. L_D is 0.0255 and L_F 0.0193, so φ is 0.24 with a 95% interval of 0.16 to 0.33, below the 0.5 that H5 sets.",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("summary lacks %q\n%s", want, got)
		}
	}
	for r, want := range summaryReadings {
		if s := rp.summary(h1, at95(study.H2Result{Verdict: study.Supported, Reading: r}), h4, h5); !strings.Contains(s, want+".") {
			t.Errorf("reading %d: summary lacks %q", r, want)
		}
	}
	if s := rp.summary(h1, at95(study.H2Result{Verdict: study.Supported, Reading: study.ReadingSideBySide, Negligible: true}), h4, h5); !strings.Contains(s, "Every model's loss is negligible, and nothing more is read.") {
		t.Error("a negligible H2 is not said")
	}
	if s := rp.summary(h1, at95(study.H2Result{Verdict: study.NotSupported}), h4, h5); strings.Contains(s, "dependence") {
		t.Error("a reading is given for an H2 that is not supported")
	}

	few := opResult{datasets: []string{"d1", "d2"}, h2: &study.H2Result{Verdict: study.NotTestable}, h3: &study.H3Result{Verdict: study.NotTestable}}
	got = rp.summary(h1, few, study.H4Result{Verdict: study.NotTestable}, study.H5Result{Verdict: study.NotTestable})
	for _, want := range []string{
		"- H2, at recall 0.95: not testable, S_0.95 holds 2 datasets, fewer than three.",
		"- H3: not testable, as for H2.",
		"- H4: not testable, the cells with seed 1 matched cover fewer than three datasets.",
		"and the 95% interval of L_D reaches zero.",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("summary lacks %q\n%s", want, got)
		}
	}
	for v, want := range map[float64]string{0.6: "above the 0.5 that H5 sets", 0.4: "below the 0.5 that H5 sets"} {
		r := study.H5Result{Verdict: study.Supported, PhiLo: v, PhiHi: v}
		if v < 0.5 {
			r.Verdict = study.NotSupported
		}
		if got := h5Position(r); got != want {
			t.Errorf("h5Position(%v) = %q, want %q", v, got, want)
		}
	}
	if got := h5Position(study.H5Result{Verdict: study.Unresolved, PhiLo: 0.3, PhiHi: 0.7}); got != "which contains the 0.5 that H5 sets" {
		t.Errorf("an unresolved H5: %q", got)
	}
	if strings.ContainsAny(got+symbols, "–—") {
		t.Error("the summary or the key to the tables holds an en or em dash")
	}
}

// TestReadingsFollowRegistration holds the readings of a supported H2 to
// the words of Section 3, code marks aside.
func TestReadingsFollowRegistration(t *testing.T) {
	reg := strings.ReplaceAll(readFile(t, filepath.Join("..", "..", "docs", "PREREGISTRATION.md")), "`", "")
	for r, s := range readings {
		if !strings.Contains(reg, s) {
			t.Errorf("reading %d: the registration lacks %q", r, s)
		}
	}
	for r, s := range summaryReadings {
		if _, words, _ := strings.Cut(s, ": "); !strings.Contains(reg, words) {
			t.Errorf("summary reading %d: the registration lacks %q", r, words)
		}
	}
}
