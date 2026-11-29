package dense

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sHyanorn/vecindex/vec"
)

// midpointCase returns five products whose sequential sum is exactly a
// midpoint between two float32 values next to a, the one farther from 0,
// while vec.Dot's order keeps a term of 2^-50 that the sequential sum loses
// against 2^30, which moves its sum past the midpoint. a must lie in
// (-1, -0.5], where 1 + s is exact, so the score shows the float32 the sum
// rounds to. The sequential sum rounds half to even: to a when a's last bit
// is 0, and then the two orders give different scores.
func midpointCase(a float32) (q, d []float32) {
	half := float32(math.Nextafter32(a, -1)-a) / 2 // half an ulp, negative
	return []float32{0x1p15, -0x1p-25, -0x1p15, a, half * 0x1p12},
		[]float32{0x1p15, 0x1p-25, 0x1p15, 1, 0x1p-12}
}

// plainRounding is scoreOf without its fallback: vec.Dot's sum, rounded.
func plainRounding(q, d []float32) float32 {
	return max((1+float32(vec.Dot(q, d)))/2, 0)
}

// scoreOf must give score's float32 to the bit: on midpoint cases, where
// the orders differ, and on random vectors over many orders of magnitude.
// Without the fallback it fails on the midpoint cases.
func TestScoreOfIsScore(t *testing.T) {
	r := rand.New(rand.NewPCG(8, 8))
	differ, broken := 0, 0
	for range 2000 {
		a := -float32(0.5 + 0.5*r.Float64())
		if a <= -1 {
			continue
		}
		q, d := midpointCase(a)
		want := score(q, d)
		if got := scoreOf(q, d, length(q), length(d)); math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("a = %v: scoreOf %v, score %v", a, got, want)
		}
		if float32(vec.Dot(q, d)) != float32(sequential(q, d)) {
			differ++
		}
		if plainRounding(q, d) != want {
			broken++
		}
	}
	if differ == 0 || broken == 0 {
		t.Fatalf("the midpoint cases do not separate the orders: %d differ, %d broken", differ, broken)
	}
	for _, n := range []int{1, 5, 17, 384, 768, 1024} {
		for range 300 {
			q, d := make([]float32, n), make([]float32, n)
			for j := range n {
				q[j] = float32(r.NormFloat64() * math.Pow(10, float64(r.IntN(8)-4)))
				d[j] = float32(r.NormFloat64() * math.Pow(10, float64(r.IntN(8)-4)))
			}
			if got, want := scoreOf(q, d, length(q), length(d)), score(q, d); math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("n %d: scoreOf %v, score %v", n, got, want)
			}
		}
	}
}

func sequential(q, d []float32) float64 {
	var s float64
	for j := range d {
		s += float64(q[j]) * float64(d[j])
	}
	return s
}

// Search uses scoreOf with the index's bound on the rows, so it scores a
// midpoint case as score does.
func TestSearchScoresMidpointsAsScore(t *testing.T) {
	q, d := midpointCase(-0.75)
	if float32(vec.Dot(q, d)) == float32(sequential(q, d)) {
		t.Fatal("precondition: -0.75 does not separate the orders")
	}
	x := &Index{IDs: []string{"a", "b"}, Vecs: append(append([]float32(nil), d...), make([]float32, len(d))...)}
	// b, the zero vector, scores 0.5 and ranks first.
	hits := x.Search(q, 2)
	if want := float64(score(q, d)); hits[1].DocID != "a" || hits[1].Score != want || want == float64(plainRounding(q, d)) {
		t.Fatalf("Search = %v, want a at %v", hits, want)
	}
}
