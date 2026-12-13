package topcheck

import (
	"math"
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
		{"comparator tie of a document the reference ranks lower", hits("a", 0.9, "b", 0.8), hits("a", 0.9, "z", 0.8, "b", 0.8), 0, "tie", 0},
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
		if got := steps(c.a, c.b); got != c.n {
			t.Errorf("steps(%v, %v) = %d, want %d", c.a, c.b, got, c.n)
		}
	}
}
