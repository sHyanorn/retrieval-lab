package topcheck

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func hits(pairs ...any) []eval.Hit {
	var hs []eval.Hit
	for i := 0; i < len(pairs); i += 2 {
		hs = append(hs, eval.Hit{DocID: pairs[i].(string), Score: pairs[i+1].(float64)})
	}
	return hs
}

// up returns v moved n float32 steps up.
func up(v float64, n int) float64 {
	f := float32(v)
	for range n {
		f = math.Nextafter32(f, float32(math.Inf(1)))
	}
	return float64(f)
}

func TestCheck(t *testing.T) {
	ref := hits("a", 0.9, "b", 0.8, "c", 0.8, "d", 0.7, "e", 0.5)
	cases := []struct {
		name    string
		ref     []eval.Hit
		got     []eval.Hit
		ulps    int
		outcome string
		rank    int
	}{
		{"equal", ref, hits("a", 0.9, "b", 0.8, "c", 0.8, "d", 0.7, "e", 0.5), 0, "equal", 0},
		{"reference tie swapped", ref, hits("a", 0.9, "c", 0.8, "b", 0.8, "d", 0.7, "e", 0.5), 0, "tie", 0},
		{"order wrong", ref, hits("b", 0.9, "a", 0.8, "c", 0.8, "d", 0.7, "e", 0.5), 0, "differs", 1},
		{"one missing", ref, hits("a", 0.9, "b", 0.8, "c", 0.8, "d", 0.7), 0, "differs", 5},
		{"other document", ref, hits("a", 0.9, "b", 0.8, "c", 0.8, "x", 0.7, "e", 0.5), 0, "differs", 4},
		{"comparator tie", ref, hits("a", 0.9, "b", 0.8, "d", 0.75, "c", 0.75, "e", 0.5), 0, "tie", 0},
		{"comparator tie of a document the reference ranks lower", hits("a", 0.9, "b", 0.8, "z", 0.7), hits("a", 0.9, "z", 0.8, "b", 0.8), 0, "tie", 0},
		{"a comparator document after the whole reference", hits("a", 0.9, "b", 0.8), hits("a", 0.9, "b", 0.8, "z", 0.8), 0, "differs", 3},
		{"within the tolerance", hits("a", 0.9, "b", up(0.6, 3), "c", 0.6), hits("a", 0.9, "c", 0.61, "b", 0.6), 4, "ulps", 0},
		{"beyond the tolerance", hits("a", 0.9, "b", up(0.6, 5), "c", 0.6), hits("a", 0.9, "c", 0.61, "b", 0.6), 4, "differs", 2},
		{"swaps chained out of the top 10", hits("a", 0.9, "b", 0.9, "c", 0.8, "d", 0.7, "e", 0.6, "f", 0.5, "g", 0.4, "h", 0.3, "i", 0.2, "j", 0.15, "x", 0.1),
			hits("b", 0.9, "x", 0.9, "c", 0.8, "d", 0.7, "e", 0.6, "f", 0.5, "g", 0.4, "h", 0.3, "i", 0.2, "j", 0.15), 0, "differs", 1},
		{"a tie across rank 10", hits("a", 0.9, "b", 0.8, "c", 0.7, "d", 0.6, "e", 0.5, "f", 0.4, "g", 0.3, "h", 0.25, "i", 0.2, "j", 0.1, "k", 0.1),
			hits("a", 0.9, "b", 0.8, "c", 0.7, "d", 0.6, "e", 0.5, "f", 0.4, "g", 0.3, "h", 0.25, "i", 0.2, "k", 0.1), 0, "tie", 0},
		{"tolerance off", hits("a", 0.9, "b", up(0.6, 1), "c", 0.6), hits("a", 0.9, "c", 0.61, "b", 0.6), 0, "differs", 2},
	}
	for _, c := range cases {
		res := Check(eval.Run{"q": c.ref}, eval.Run{"q": c.got}, c.ulps)
		if res.Queries != 1 {
			t.Fatalf("%s: %d queries", c.name, res.Queries)
		}
		var out Query
		if len(res.Listed) == 1 {
			out = res.Listed[0]
		} else {
			out.Outcome = "equal"
		}
		if out.Outcome != c.outcome || out.Rank != c.rank {
			t.Errorf("%s: %+v, want %s at rank %d", c.name, out, c.outcome, c.rank)
		}
		if res.Passed() != (c.outcome != "differs") {
			t.Errorf("%s: passed %v", c.name, res.Passed())
		}
	}
}

// Only the first 10 are checked, and a query the comparator lacks differs.
func TestCheckDepthAndMissing(t *testing.T) {
	var ref, got []eval.Hit
	for i := range 12 {
		ref = append(ref, eval.Hit{DocID: string(rune('a' + i)), Score: float64(20 - i)})
		got = append(got, eval.Hit{DocID: string(rune('a' + i)), Score: float64(20 - i)})
	}
	got[10], got[11] = got[11], got[10]
	res := Check(eval.Run{"q": ref, "r": ref}, eval.Run{"q": got}, 0)
	if res.Equal != 1 || res.Differs != 1 || res.Listed[0].QID != "r" || res.Listed[0].Rank != 1 {
		t.Fatalf("%+v", res)
	}
}

func TestSteps(t *testing.T) {
	for _, c := range []struct {
		a, b float64
		n    int
	}{{1, 1, 0}, {up(1, 3), 1, 3}, {1, up(1, 3), 3}, {0, float64(math.SmallestNonzeroFloat32), 1}, {-float64(math.SmallestNonzeroFloat32), float64(math.SmallestNonzeroFloat32), 2}} {
		if got := Steps(c.a, c.b); got != c.n {
			t.Errorf("Steps(%v, %v) = %d, want %d", c.a, c.b, got, c.n)
		}
	}
}

func TestCheckDepth(t *testing.T) {
	ref := eval.Run{"q": hits("a", 0.9, "b", 0.8, "c", 0.7, "d", 0.6)}
	// At depth 2 the third rank is not compared; at depth 3 it is.
	got := eval.Run{"q": hits("a", 0.9, "b", 0.8, "x", 0.7)}
	if r := CheckDepth(ref, got, 0, 2); !r.Passed() || r.Depth != 2 {
		t.Errorf("depth 2: %+v", r)
	}
	if r := CheckDepth(ref, got, 0, 3); r.Passed() || r.Listed[0].Rank != 3 {
		t.Errorf("depth 3: %+v", r)
	}
	if r := Check(ref, ref, 0); r.Depth != K || r.Equal != 1 {
		t.Errorf("Check: %+v", r)
	}
}

func TestHybrid(t *testing.T) {
	// Qdrant's lists: a and b in both, c only sparse at rank 3, d only dense
	// at rank 3, so c and d tie in RRF.
	sparse := eval.Run{"q": hits("a", 9.0, "b", 8.0, "c", 7.0)}
	dense := eval.Run{"q": hits("b", 0.9, "a", 0.8, "d", 0.7)}
	refSparse := eval.Run{"q": hits("a", 9.0, "b", 8.0, "c", 7.0, "e", 6.0)}
	refDense := eval.Run{"q": hits("b", 0.9, "a", 0.8, "d", 0.7, "e", 0.6)}
	cases := []struct {
		name                          string
		hybrid, sparse, dense         eval.Run
		fusion, sparseOK, denseOK, ok bool
	}{
		{"as RRF computes it", eval.Run{"q": hits("a", 0.0325, "b", 0.0325, "c", 0.016, "d", 0.016)}, sparse, dense, true, true, true, true},
		{"equal fused scores swapped", eval.Run{"q": hits("b", 0.0325, "a", 0.0325, "d", 0.016, "c", 0.016)}, sparse, dense, true, true, true, true},
		{"fused order wrong", eval.Run{"q": hits("c", 0.0325, "a", 0.0325, "b", 0.016, "d", 0.016)}, sparse, dense, false, true, true, false},
		{"a document of neither list", eval.Run{"q": hits("a", 0.0325, "b", 0.0325, "c", 0.016, "e", 0.016)}, sparse, dense, false, true, true, false},
		{"sparse list differs from this system's", eval.Run{"q": hits("a", 0.0325, "b", 0.0325, "e", 0.016, "d", 0.016)},
			eval.Run{"q": hits("a", 9.0, "b", 8.0, "e", 7.0)}, dense, true, false, true, false},
		{"dense list differs from this system's", eval.Run{"q": hits("a", 0.0325, "b", 0.0325, "c", 0.016, "e", 0.016)},
			sparse, eval.Run{"q": hits("b", 0.9, "a", 0.8, "e", 0.7)}, true, true, false, false},
		{"hits for a query its lists lack", eval.Run{"q": hits("a", 0.0325, "b", 0.0325, "c", 0.016, "d", 0.016), "q2": hits("a", 1.0)}, sparse, dense, false, true, true, false},
	}
	for _, c := range cases {
		r := Hybrid(c.hybrid, c.sparse, c.dense, refSparse, refDense, 3, 3, 0)
		if r.Fusion.Passed() != c.fusion || r.Sparse.Passed() != c.sparseOK || r.Dense.Passed() != c.denseOK || r.Passed != c.ok {
			t.Errorf("%s: fusion %v sparse %v dense %v passed %v", c.name, r.Fusion.Passed(), r.Sparse.Passed(), r.Dense.Passed(), r.Passed)
		}
	}
	// The depths cut Qdrant's lists before RRF: at a sparse depth of 2, c
	// leaves the fusion.
	r := Hybrid(eval.Run{"q": hits("a", 0.0325, "b", 0.0325, "d", 0.016)}, sparse, dense, refSparse, refDense, 2, 3, 0)
	if !r.Fusion.Passed() {
		t.Errorf("depth 2: %+v", r.Fusion)
	}
}

func TestCheckQueryOnlyInComparator(t *testing.T) {
	ref := eval.Run{"q": hits("a", 0.9)}
	got := eval.Run{"q": hits("a", 0.9), "q2": hits("z", 1.0), "q3": nil}
	r := CheckDepth(ref, got, 0, 10)
	if r.Passed() || r.Queries != 2 || r.Differs != 1 || len(r.Listed) != 1 || r.Listed[0].QID != "q2" {
		t.Fatalf("%+v, want q2 differing and q3 ignored", r)
	}
}

func TestExactRRFTies(t *testing.T) {
	// x at rank 39 of both lists and y at rank 171 and 3 both score 2/99
	// exactly; float64 sums give x the higher score.
	var a, b []eval.Hit
	for i := range 171 {
		a = append(a, eval.Hit{DocID: fmt.Sprintf("s%03d", i), Score: float64(1000 - i)})
	}
	for i := range 39 {
		b = append(b, eval.Hit{DocID: fmt.Sprintf("d%03d", i), Score: float64(1000 - i)})
	}
	a[38].DocID, b[38].DocID = "x", "x"
	a[170].DocID, b[2].DocID = "y", "y"
	fused := ExactRRF(eval.Run{"q": a}, eval.Run{"q": b}, 1000, 100)
	score := map[string]float64{}
	for _, h := range fused["q"] {
		score[h.DocID] = h.Score
	}
	if score["x"] != score["y"] {
		t.Fatalf("x %v, y %v: want equal scores", score["x"], score["y"])
	}
	// Qdrant's order, y before x, is a tie.
	hy := slices.Clone(fused["q"][:K])
	if hy[0].DocID != "x" || hy[1].DocID != "y" {
		t.Fatalf("top 2 %v, want x then y", hy[:2])
	}
	hy[0], hy[1] = hy[1], hy[0]
	if r := CheckDepth(fused, eval.Run{"q": hy}, 0, K); !r.Passed() || r.Tie != 1 {
		t.Fatalf("swap of x and y: %+v", r)
	}
}
