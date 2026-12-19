package selection

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/fusion"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/study"
)

// The known answers below were worked out by hand for a synthetic fixture
// of four queries and two documents, and the reference values were
// computed with this module at 62ee224 by an independent program: the
// split, the reference nDCG@10, the A losses, the finalists, the selection,
// the B report and its interval, and the intervals a wrong method gives.
// Durations and graph hits are supplied, not measured.

func near(got, want float64) bool { return math.Abs(got-want) <= 1e-14 }

// d is nDCG@10 of a query whose one relevant document is at rank 2.
var d = 1 / math.Log2(3)

// Families P and Q of the fixture: two codes of one hybrid configuration.
var (
	p10 = Config{"float32", "float32", 10, 10, 100}
	p20 = Config{"float32", "float32", 20, 10, 100}
	q10 = Config{"float32", "int8", 10, 10, 100}
	q20 = Config{"float32", "int8", 20, 10, 100}
)

type fixture struct {
	ids      []string
	a, b     []string
	bm, full eval.Run
	qrels    eval.Qrels
	ref      Reference // the exact hybrid's nDCG@10
	denseRef Reference // the exact dense run's, the wrong reference for hybrid
	allFull  [Builds]map[string]float64
	points   []Point
	times    map[Config]map[string]float64 // supplied time per query, in µs
}

func ndcg(scores map[string]eval.Scores) map[string]float64 {
	out := make(map[string]float64, len(scores))
	for id, s := range scores {
		out[id] = s.NDCG10
	}
	return out
}

func fused(bm, dr eval.Run, bmDepth, denseDepth int) eval.Run {
	return fusion.RRF([]eval.Run{bm, dr}, []int{bmDepth, denseDepth}, 60, 1000)
}

type omission struct {
	id    string
	build int
}

// graph is the nDCG@10 per build of hybrid runs whose graph search misses
// the dense run's first hit, the relevant document, for each omission.
func (f *fixture) graph(misses ...omission) [Builds]map[string]float64 {
	var out [Builds]map[string]float64
	for s := range out {
		g := make(eval.Run, len(f.full))
		for id, hits := range f.full {
			g[id] = hits
		}
		for _, m := range misses {
			if m.build == s+1 {
				g[m.id] = f.full[m.id][1:]
			}
		}
		out[s] = ndcg(eval.Evaluate(f.qrels, fused(f.bm, g, 100, 10)))
	}
	return out
}

func timesOf(dq, c, b, a float64) map[string]float64 {
	return map[string]float64{"d": dq, "c": c, "b": b, "a": a}
}

func newFixture(t *testing.T) *fixture {
	t.Helper()
	f := &fixture{ids: []string{"a", "d", "b", "c"}}
	f.a, f.b = Split(f.ids)
	idx, err := bm25.Build(filepath.Join(t.TempDir(), "bm25"), func(emit func(beir.Doc) error) error {
		for _, doc := range []beir.Doc{{ID: "decoy", Text: "cobalt"}, {ID: "good", Text: "amber"}} {
			if err := emit(doc); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { idx.Close() }) //nolint:errcheck // test cleanup
	queries := map[string]string{}
	f.full, f.qrels = eval.Run{}, eval.Qrels{}
	index := dense.Index{IDs: []string{"decoy", "good"}, Vecs: []float32{0, 1, 1, 0}}
	for _, id := range f.ids {
		queries[id] = "cobalt"
		if id == "b" {
			queries[id] = "amber"
		}
		f.full[id] = index.Search([]float32{1, 0}, 1000)
		f.qrels[id] = map[string]int{"good": 1}
	}
	var exhaustive, maxScore bytes.Buffer
	if _, err := eval.RunQueries(&exhaustive, idx.SearchExhaustive, queries, 1000, "fixture"); err != nil {
		t.Fatal(err)
	}
	if _, err := eval.RunQueries(&maxScore, idx.Search, queries, 1000, "fixture"); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(exhaustive.Bytes(), maxScore.Bytes()) {
		t.Fatal("the two BM25 evaluations wrote different runs")
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(maxScore.Bytes())); got != "0a4e0442c16e315a2cc27cd70d91d6f17a29e42f53fdde639268e72f2c1706ee" {
		t.Fatalf("BM25 run sha256 %s", got)
	}
	if f.bm, err = eval.ReadRun(bytes.NewReader(maxScore.Bytes())); err != nil {
		t.Fatal(err)
	}
	f.ref = ndcg(eval.Evaluate(f.qrels, fused(f.bm, f.full, 1000, 1000)))
	f.denseRef = ndcg(eval.Evaluate(f.qrels, f.full))
	f.allFull = f.graph()
	f.points = []Point{
		{p20, f.allFull},
		{q10, f.graph(omission{"c", 2})},
		{q20, f.allFull},
		{p10, f.graph(omission{"a", 1})},
	}
	f.times = map[Config]map[string]float64{
		p20: timesOf(1, 1, 8, 8),
		q10: timesOf(0.5, 0.5, 8, 8),
		q20: timesOf(2, 10, 8, 8),
		p10: timesOf(4, 6, 8, 8),
	}
	return f
}

// records are cmd/serve -times records of the queries ids, every pass
// timing each query at its supplied time in µs, pass 0 a thousand times
// slower.
func records(times map[string]float64, ids []string) []serve.TimeRecord {
	var out []serve.TimeRecord
	for p := range Passes {
		for _, id := range ids {
			ns := int64(times[id] * 1000)
			if p == 0 {
				ns *= 1000
			}
			out = append(out, serve.TimeRecord{Pass: p, Query: id, Total: ns + 7, BM25: ns / 2, Dense: ns - ns/2})
		}
	}
	return out
}

// candidates times the finalists of points on half a as the protocol does,
// from records of a alone.
func (f *fixture) candidates(t *testing.T, points []Point, times map[Config]map[string]float64) []Candidate {
	t.Helper()
	ratings, err := Rate(points, f.ref, f.a)
	if err != nil {
		t.Fatal(err)
	}
	var out []Candidate
	for _, r := range Finalists(ratings) {
		ns, err := Searches(records(times[r.Config], f.a), f.a)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, Candidate{r, ns, 0})
	}
	return out
}

func (f *fixture) selectA(t *testing.T, points []Point, times map[Config]map[string]float64) (Candidate, error) {
	t.Helper()
	return Pick(f.candidates(t, points, times))
}

func TestFixtureSplitAndReference(t *testing.T) {
	f := newFixture(t)
	if !slices.Equal(f.a, []string{"d", "c"}) || !slices.Equal(f.b, []string{"b", "a"}) {
		t.Fatalf("split A=%v B=%v, want A=[d c] B=[b a]", f.a, f.b)
	}
	for _, id := range f.ids {
		want := d
		if id == "b" {
			want = 1
		}
		if !near(f.ref[id], want) || f.denseRef[id] != 1 {
			t.Errorf("reference of %s: hybrid %.12f dense %.12f", id, f.ref[id], f.denseRef[id])
		}
	}
	if got := fmt.Sprintf("%.12f", f.ref["a"]); got != "0.630929753571" {
		t.Errorf("reference of a %s", got)
	}
}

func TestFixtureSelection(t *testing.T) {
	f := newFixture(t)
	ratings, err := Rate(f.points, f.ref, f.a)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range ratings {
		want := 0.0
		if r.Config == q10 {
			want = d / 6
		}
		if !near(r.Loss, want) {
			t.Errorf("%v: A loss %.12f, want %.12f", r.Config, r.Loss, want)
		}
	}
	if got := fmt.Sprintf("%.12f", ratings[1].Loss); got != "0.105154958929" {
		t.Errorf("Q/10's A loss %s", got)
	}
	fin := Finalists(ratings)
	if len(fin) != 2 || fin[0].Config != p10 || fin[1].Config != q20 {
		t.Fatalf("finalists %v, want P/10 and Q/20", fin)
	}
	cands := f.candidates(t, f.points, f.times)
	if cands[0].Time != 5000 || cands[1].Time != 6000 {
		t.Fatalf("finalists' times %d and %d ns, want 5000 and 6000", cands[0].Time, cands[1].Time)
	}
	win, err := Pick(cands)
	if err != nil || win.Config != p10 {
		t.Fatalf("selected %v (%v), want P/10", win.Config, err)
	}
	sel, err := Find(f.points, win.Config)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := ReportB(*sel, f.ref, f.b)
	if err != nil {
		t.Fatal(err)
	}
	if !near(rep.Loss, d/6) || !near(rep.Low, 0) || !near(rep.High, d/3) || !near(rep.Build1, d/2) || !rep.Above || rep.Queries != 2 {
		t.Fatalf("B report %+v", rep)
	}
	got := fmt.Sprintf("%.12f [%.12f, %.12f] %.12f", rep.Loss, rep.Low, rep.High, rep.Build1)
	if got != "0.105154958929 [0.000000000000, 0.210309917857] 0.315464876786" {
		t.Fatalf("B report %s", got)
	}
}

func TestMargin(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value float64
		want  bool
	}{
		{"below", math.Nextafter(Delta, 0), true},
		{"equal", Delta, true},
		{"above", math.Nextafter(Delta, math.Inf(1)), false},
	} {
		zero := map[string]float64{"d": 0, "c": 0}
		points := []Point{{p10, [Builds]map[string]float64{zero, zero, zero}}}
		ref := Reference{"d": tc.value, "c": tc.value}
		ratings, err := Rate(points, ref, []string{"d", "c"})
		if err != nil {
			t.Fatal(err)
		}
		if ratings[0].Loss != tc.value || (len(Finalists(ratings)) == 1) != tc.want {
			t.Errorf("margin %s: loss %.18g, finalists %v", tc.name, ratings[0].Loss, Finalists(ratings))
		}
		rep, err := ReportB(points[0], ref, []string{"d", "c"})
		if err != nil || rep.Loss != tc.value || rep.Above == tc.want {
			t.Errorf("margin %s on B: %+v (%v)", tc.name, rep, err)
		}
	}
}

// TestNoCandidate misses query c on every build of every point: no
// configuration reaches δ on A.
func TestNoCandidate(t *testing.T) {
	f := newFixture(t)
	missC := f.graph(omission{"c", 1}, omission{"c", 2}, omission{"c", 3})
	failed := slices.Clone(f.points)
	for i := range failed {
		for s := range Builds {
			m := make(map[string]float64)
			for id, v := range failed[i].NDCG[s] {
				m[id] = v
			}
			m["c"] = missC[s]["c"]
			failed[i].NDCG[s] = m
		}
	}
	ratings, err := Rate(failed, f.ref, f.a)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range ratings {
		if !near(r.Loss, d/2) {
			t.Errorf("%v: A loss %.12f, want d/2", r.Config, r.Loss)
		}
	}
	if _, err := f.selectA(t, failed, f.times); !errors.Is(err, ErrNone) {
		t.Fatalf("selected with no point at δ: %v", err)
	}
}

// TestBDoesNotSelect changes B's quality and B's times: the selection stays
// P/10, and only the report moves with B's quality.
func TestBDoesNotSelect(t *testing.T) {
	f := newFixture(t)
	for _, order := range [][]int{{0, 1, 2, 3}, {3, 1, 2, 0}} {
		points := make([]Point, len(order))
		for i, j := range order {
			points[i] = f.points[j]
		}
		base, err := f.selectA(t, points, f.times)
		if err != nil || base.Config != p10 {
			t.Fatalf("order %v: selected %v (%v)", order, base.Config, err)
		}
		quality := slices.Clone(points)
		sel, err := Find(quality, p10)
		if err != nil {
			t.Fatal(err)
		}
		sel.NDCG = f.allFull
		if got, err := f.selectA(t, quality, f.times); err != nil || got != base {
			t.Fatalf("order %v: B's quality changed the selection to %+v (%v)", order, got, err)
		}
		rep, err := ReportB(*sel, f.ref, f.b)
		if err != nil || rep.Loss != 0 || rep.Low != 0 || rep.High != 0 || rep.Build1 != 0 || rep.Above {
			t.Fatalf("order %v: B report after B's quality changed: %+v (%v)", order, rep, err)
		}
		slow := map[Config]map[string]float64{}
		for c, m := range f.times {
			slow[c] = m
		}
		slow[p10], slow[q20] = timesOf(4, 6, 100, 100), timesOf(2, 10, 1, 1)
		if got, err := f.selectA(t, points, slow); err != nil || got != base {
			t.Fatalf("order %v: B's times changed the selection to %+v (%v)", order, got, err)
		}
	}
}

// TestWrongMethodsSelectOtherwise shows that the fixture tells D021's
// method from each wrong one: each of these would select another point.
func TestWrongMethodsSelectOtherwise(t *testing.T) {
	f := newFixture(t)
	ratings, err := Rate(f.points, f.ref, f.a)
	if err != nil {
		t.Fatal(err)
	}
	// The fastest point at δ, not each family's smallest ef: P/20.
	var all []Candidate
	for _, r := range ratings {
		if r.Loss <= Delta {
			ns, err := Searches(records(f.times[r.Config], f.a), f.a)
			if err != nil {
				t.Fatal(err)
			}
			all = append(all, Candidate{r, ns, 0})
		}
	}
	if got, err := Pick(all); err != nil || got.Config != p20 {
		t.Errorf("time first selected %v (%v), want P/20", got.Config, err)
	}
	// Build 1 alone: Q/10.
	var build1 []Rating
	for i := range f.points {
		l, _, err := loss(&f.points[i], f.ref, f.a, true)
		if err != nil {
			t.Fatal(err)
		}
		build1 = append(build1, Rating{f.points[i].Config, l})
	}
	var cands []Candidate
	for _, r := range Finalists(build1) {
		ns, err := Searches(records(f.times[r.Config], f.a), f.a)
		if err != nil {
			t.Fatal(err)
		}
		cands = append(cands, Candidate{r, ns, 0})
	}
	if got, err := Pick(cands); err != nil || got.Config != q10 {
		t.Errorf("build 1 alone selected %v (%v), want Q/10", got.Config, err)
	}
	// The exact dense run as the hybrid's reference: none.
	wrong, err := Rate(f.points, f.denseRef, f.a)
	if err != nil {
		t.Fatal(err)
	}
	if fin := Finalists(wrong); len(fin) != 0 {
		t.Errorf("the dense reference left finalists %v", fin)
	}
	// Times over both halves, with B's times changed: Q/20.
	slow := map[Config]map[string]float64{p10: timesOf(4, 6, 100, 100), q20: timesOf(2, 10, 1, 1)}
	both := slices.Concat(f.a, f.b)
	cands = cands[:0]
	for _, r := range Finalists(ratings) {
		ns, err := Searches(records(slow[r.Config], both), both)
		if err != nil {
			t.Fatal(err)
		}
		cands = append(cands, Candidate{r, ns, 0})
	}
	if got, err := Pick(cands); err != nil || got.Config != q20 {
		t.Errorf("times over both halves selected %v (%v), want Q/20", got.Config, err)
	}
	// Falling back to a finalist whose B loss is at δ: Q/20.
	cands = cands[:0]
	for _, c := range f.candidates(t, f.points, f.times) {
		p, err := Find(f.points, c.Config)
		if err != nil {
			t.Fatal(err)
		}
		if rep, err := ReportB(*p, f.ref, f.b); err == nil && !rep.Above {
			cands = append(cands, c)
		}
	}
	if got, err := Pick(cands); err != nil || got.Config != q20 {
		t.Errorf("the B fallback selected %v (%v), want Q/20", got.Config, err)
	}
	// Times of B's queries in the records of half A are refused.
	if _, err := Searches(records(f.times[p10], both), f.a); err == nil || !strings.Contains(err.Error(), "not in half A") {
		t.Errorf("Median took B's queries: %v", err)
	}
}

// TestUnpairedInterval draws the reference's query and the point's query
// independently: the interval that a paired bootstrap must not give.
func TestUnpairedInterval(t *testing.T) {
	f := newFixture(t)
	p, err := Find(f.points, p10)
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(study.Seed, 0))
	draws := make([]float64, study.Resamples)
	for i := range draws {
		for range f.b {
			x, y := f.b[r.IntN(len(f.b))], f.b[r.IntN(len(f.b))]
			s, err := p.score(y, false)
			if err != nil {
				t.Fatal(err)
			}
			draws[i] += f.ref[x] - s
		}
		draws[i] /= float64(len(f.b))
	}
	slices.Sort(draws)
	lo, hi := study.Interval95(draws)
	if got := fmt.Sprintf("[%.12f, %.12f]", lo, hi); got != "[-0.369070246429, 0.579380164286]" {
		t.Fatalf("unpaired interval %s", got)
	}
	rep, err := ReportB(*p, f.ref, f.b)
	if err != nil || rep.Low == lo || rep.High == hi {
		t.Fatalf("the paired interval [%g, %g] equals the unpaired one (%v)", rep.Low, rep.High, err)
	}
}

func TestFind(t *testing.T) {
	f := newFixture(t)
	missing := slices.DeleteFunc(slices.Clone(f.points), func(p Point) bool { return p.Config == p10 })
	if _, err := Find(missing, p10); err == nil || err.Error() != "missing point float32-float32-ef10-d10-b100" {
		t.Errorf("missing: %v", err)
	}
	dup := append(slices.Clone(f.points), f.points[3])
	if _, err := Find(dup, p10); err == nil || err.Error() != "duplicate point float32-float32-ef10-d10-b100" {
		t.Errorf("duplicate: %v", err)
	}
	if _, err := Rate(dup, f.ref, f.a); err == nil {
		t.Error("Rate took a duplicate point")
	}
	gap := slices.Clone(f.points)
	gap[0].NDCG[2] = map[string]float64{"d": 1}
	if _, err := Rate(gap, f.ref, f.a); err == nil || !strings.Contains(err.Error(), "build 3 has no nDCG@10 of query c") {
		t.Errorf("a missing query: %v", err)
	}
}

func TestSplitOdd(t *testing.T) {
	a, b := Split([]string{"a", "d", "b", "c", "e"})
	if len(a) != 2 || len(b) != 3 {
		t.Fatalf("A=%v B=%v", a, b)
	}
	all := slices.Concat(a, b)
	if !slices.IsSortedFunc(all, func(x, y string) int {
		sx, sy := sha256.Sum256([]byte(x)), sha256.Sum256([]byte(y))
		return bytes.Compare(sx[:], sy[:])
	}) {
		t.Fatalf("not in SHA-256 order: %v", all)
	}
}

func TestMedian(t *testing.T) {
	ids := []string{"x", "y"}
	var recs []serve.TimeRecord
	// Pass means 1 (the warm-up, faster than any kept), 10, 1000, 20, 31:
	// the median of the four kept is (20 + 31) / 2 = 25.5, rounded to 26
	// ns; with the warm-up kept it would be 15.
	for p, pair := range [][2]int64{{1, 1}, {5, 15}, {1000, 1000}, {20, 20}, {30, 32}} {
		for i, id := range ids {
			recs = append(recs, serve.TimeRecord{Pass: p, Query: id, Total: pair[i], Encode: 1e6, BM25: pair[i] - 1, Fuse: 1})
		}
	}
	if got, err := Median(recs, ids, Total); err != nil || got != 26 {
		t.Fatalf("Median by Total = %d (%v), want 26", got, err)
	}
	if got, err := PassMeans(recs, ids, Total); err != nil || !slices.Equal(got, []float64{10, 1000, 20, 31}) {
		t.Fatalf("PassMeans by Total = %v (%v), want the kept passes' means in order", got, err)
	}

	for name, bad := range map[string][]serve.TimeRecord{
		"a pass short":  recs[:len(recs)-1],
		"a query twice": append(slices.Clone(recs), recs[2]),
		"pass 5":        append(slices.Clone(recs), serve.TimeRecord{Pass: 5, Query: "x"}),
	} {
		if _, err := Median(bad, ids, Total); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// TestMedianP99 takes each kept pass's p99 by nearest rank and their
// median: of 100 queries timed 1 to 100 ns plus 0, 10, 1000 and 20 in
// passes 1 to 4, the p99s are 99, 109, 1099 and 119, so (109 + 119) / 2 =
// 114. The maximum would give 115, and the warm-up, 10^6 ns slower, is
// left out.
func TestMedianP99(t *testing.T) {
	var ids []string
	for i := range 100 {
		ids = append(ids, fmt.Sprint(i))
	}
	var recs []serve.TimeRecord
	for p, off := range []int64{1e6, 0, 10, 1000, 20} {
		for i, id := range ids {
			recs = append(recs, serve.TimeRecord{Pass: p, Query: id, Total: int64(i+1) + off})
		}
	}
	if got, err := MedianP99(recs, ids, Total); err != nil || got != 114 {
		t.Fatalf("MedianP99 = %d (%v), want 114", got, err)
	}
	if _, err := MedianP99(recs[:len(recs)-1], ids, Total); err == nil {
		t.Fatal("a pass short: no error")
	}
}

// TestSearches sums the stages' medians: BM25's passes 10, 20, 40, 1000
// and HNSW's 1000, 40, 20, 10 have medians 30 and 30, so 60 with fusion's
// 0; the median of the per-pass sums, 1010, 60, 60, 1010, would be 535.
// The encoder's stage is left out.
func TestSearches(t *testing.T) {
	var recs []serve.TimeRecord
	for p, v := range [][2]int64{{5, 5}, {10, 1000}, {20, 40}, {40, 20}, {1000, 10}} {
		recs = append(recs, serve.TimeRecord{Pass: p, Query: "x", BM25: v[0], Dense: v[1], Encode: 7e6, Total: 8e6})
	}
	if got, err := Searches(recs, []string{"x"}); err != nil || got != 60 {
		t.Fatalf("Searches = %d (%v), want 60", got, err)
	}
}

func TestPickOrder(t *testing.T) {
	c := func(ef, dd, bd int, ns, bytes int64) Candidate {
		return Candidate{Rating{Config{"float32", "float32", ef, dd, bd}, 0}, ns, bytes}
	}
	for _, tc := range []struct {
		name string
		in   []Candidate
		want Candidate
	}{
		{"time", []Candidate{c(10, 10, 100, 6, 1), c(20, 10, 100, 5, 9)}, c(20, 10, 100, 5, 9)},
		{"bytes", []Candidate{c(10, 10, 100, 5, 2), c(20, 10, 100, 5, 1)}, c(20, 10, 100, 5, 1)},
		{"ef", []Candidate{c(20, 10, 100, 5, 1), c(10, 100, 1000, 5, 1)}, c(10, 100, 1000, 5, 1)},
		{"dense depth", []Candidate{c(100, 100, 100, 5, 1), c(100, 10, 1000, 5, 1)}, c(100, 10, 1000, 5, 1)},
		{"BM25 depth", []Candidate{c(100, 10, 1000, 5, 1), c(100, 10, 100, 5, 1)}, c(100, 10, 100, 5, 1)},
	} {
		for _, in := range [][]Candidate{tc.in, {tc.in[1], tc.in[0]}} {
			if got, err := Pick(in); err != nil || got != tc.want {
				t.Errorf("%s: picked %+v (%v)", tc.name, got, err)
			}
		}
	}
	tie := c(10, 10, 100, 5, 1)
	other := tie
	other.Code = "int8"
	if _, err := Pick([]Candidate{tie, other}); err == nil {
		t.Error("a full tie picked one")
	}
}

func TestEndToEnd(t *testing.T) {
	c := func(enc, code string, ns int64) Candidate {
		return Candidate{Rating{Config{enc, code, 40, 10, 100}, 0}, ns, 0}
	}
	within := []Candidate{c("float32", "float32", 300), c("float32", "int8", 200), c("int8", "float32", 250), c("int8", "binary", 260)}
	// Whole times: float32's search winner (int8 code) is slower whole
	// than its other finalist, which must not matter; across encoders the
	// whole times decide.
	whole := map[Config]int64{
		within[0].Config: 1000, within[1].Config: 5000,
		within[2].Config: 4000, within[3].Config: 100,
	}
	var asked []Config
	f := func(cfg Config) (int64, int64, error) {
		asked = append(asked, cfg)
		return whole[cfg], 0, nil
	}
	got, err := EndToEnd(within, f)
	if err != nil || got.Config != within[2].Config || got.Time != 4000 {
		t.Fatalf("selected %+v (%v), want int8 encoder, float32 code, 4000 ns", got, err)
	}
	if len(asked) != 2 || asked[0] != within[1].Config || asked[1] != within[2].Config {
		t.Fatalf("timed whole %v, want each encoder's winner by its searches", asked)
	}
	if _, err := EndToEnd(within[:2], f); err != nil {
		t.Fatalf("one encoder alone: %v", err)
	}
}

func TestCompareBlocks(t *testing.T) {
	ones := func(pos, neg int) ([]float64, []float64) {
		var x, y []float64
		for range pos {
			x, y = append(x, 2), append(y, 1)
		}
		for range neg {
			x, y = append(x, 1), append(y, 2)
		}
		return x, y
	}
	// Ten blocks, one with x below y: a resample's mean is (10 − 2k) / 10
	// for k draws of that block, binomial(10, 0.1). P(k ≥ 4) = 0.0128 and
	// P(k ≥ 3) = 0.0702, so the 250th of 10,000 sorted means is at k = 3:
	// 0.4; P(k = 0) = 0.349 puts the upper end at 1.
	x, y := ones(9, 1)
	got, err := CompareBlocks(x, y)
	if err != nil || !near(got.Mean, 0.8) || !near(got.Low, 0.4) || !near(got.High, 1) || !got.Differ || !got.Resolved {
		t.Fatalf("9 to 1: %+v (%v)", got, err)
	}
	// Five each way: P(k ≥ 8) = 0.0547 and P(k ≥ 9) = 0.0107 put the ends
	// at ∓0.6, and the interval holds 0.
	x, y = ones(5, 5)
	got, err = CompareBlocks(x, y)
	if err != nil || got.Mean != 0 || !near(got.Low, -0.6) || !near(got.High, 0.6) || got.Differ {
		t.Fatalf("5 to 5: %+v (%v)", got, err)
	}
	// Nine blocks are not resolved, however one-sided.
	x, y = ones(9, 0)
	got, err = CompareBlocks(x, y)
	if err != nil || got.Resolved || got.Differ || got.Mean != 1 {
		t.Fatalf("9 blocks: %+v (%v)", got, err)
	}
	if _, err := CompareBlocks([]float64{1}, nil); err == nil {
		t.Error("unpaired blocks compared")
	}
}

// independent95 draws the bootstrap of the mean of d as study.Bootstrap
// does, resample by resample and value by value from a fresh PCG of
// study.Seed, and returns the 250th and 9,750th of the 10,000 sorted
// means, counted from 1.
func independent95(d []float64) (float64, float64) {
	r := rand.New(rand.NewPCG(study.Seed, 0))
	means := make([]float64, study.Resamples)
	for i := range means {
		var s float64
		for range d {
			s += d[r.IntN(len(d))]
		}
		means[i] = s / float64(len(d))
	}
	slices.Sort(means)
	return means[249], means[9749]
}

// TestIntervalPositions uses differences with many distinct resample
// means, where the 90% and 95% intervals differ.
func TestIntervalPositions(t *testing.T) {
	var x, y, diffs []float64
	for i := range 12 {
		v := float64(i*i) / 7
		x, y, diffs = append(x, v+1), append(y, 1), append(diffs, v)
	}
	lo, hi := independent95(diffs)
	c, err := CompareBlocks(x, y)
	if err != nil || c.Low != lo || c.High != hi {
		t.Fatalf("blocks: [%v, %v] (%v), want [%v, %v]", c.Low, c.High, err, lo, hi)
	}
	if l90, h90 := study.Interval90(study.Bootstrap(study.Strata{func() [][]float64 {
		var p [][]float64
		for _, d := range diffs {
			p = append(p, []float64{d})
		}
		return p
	}()}, study.Resamples, func(m []float64) float64 { return m[0] })); l90 == lo || h90 == hi {
		t.Fatal("the 90% and 95% intervals coincide: the test cannot tell them apart")
	}
	// ReportB over twelve queries of B whose differences are diffs.
	var b []string
	ref, one := Reference{}, map[string]float64{}
	for i, d := range diffs {
		id := fmt.Sprintf("q%02d", i)
		b = append(b, id)
		ref[id], one[id] = 1, 1-d
	}
	rep, err := ReportB(Point{p10, [Builds]map[string]float64{one, one, one}}, ref, b)
	if err != nil || !near(rep.Low, lo) || !near(rep.High, hi) {
		t.Fatalf("B: [%v, %v] (%v), want [%v, %v]", rep.Low, rep.High, err, lo, hi)
	}
}

// TestIntervalAtZero: nine blocks tie and one differs by 1, so the lower
// end is exactly 0 (P(no draw of that block) = 0.349) and the upper 0.3
// (P(k ≥ 4) = 0.0128, P(k ≥ 3) = 0.0702): an interval ending at 0 does not
// exclude it.
func TestIntervalAtZero(t *testing.T) {
	x := []float64{5, 5, 5, 5, 5, 5, 5, 5, 5, 6}
	y := []float64{5, 5, 5, 5, 5, 5, 5, 5, 5, 5}
	c, err := CompareBlocks(x, y)
	if err != nil || c.Low != 0 || !near(c.High, 0.3) || c.Differ || !c.Resolved {
		t.Fatalf("%+v (%v)", c, err)
	}
	c, err = CompareBlocks(y, x)
	if err != nil || c.High != 0 || !near(c.Low, -0.3) || c.Differ {
		t.Fatalf("reversed: %+v (%v)", c, err)
	}
}
