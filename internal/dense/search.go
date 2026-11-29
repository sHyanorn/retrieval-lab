package dense

import (
	"cmp"
	"math"
	"slices"
	"strings"
	"sync"

	"github.com/sHyanorn/vecindex/hnsw"
	"github.com/sHyanorn/vecindex/vec"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// Index holds document vectors for exact search, row i for IDs[i], all
// of one dimension.
type Index struct {
	IDs  []string
	Vecs []float32

	order []int // row k holds corpus document order[k]; nil in corpus order

	normOnce sync.Once
	maxNorm  float64 // an upper bound on every row's length
}

// score is Lucene's DOT_PRODUCT similarity, as Anserini's flat dense search
// uses it: max((1 + q·d) / 2, 0) in float32, the dot product summed in
// float64, one element after the other, and rounded.
func score(q, d []float32) float32 {
	var s float64
	for j, v := range d {
		s += float64(q[j]) * float64(v)
	}
	return max((1+float32(s))/2, 0)
}

// scoreOf is score to the bit, faster (D041). vec.Dot sums the same exact
// products in another order, with AVX2 where the CPU has it; each order is
// within γ_n Σ|q_j d_j| of the exact sum (γ_n = n u / (1 − n u), u = 2^-53),
// and Σ|q_j d_j| ≤ |q| |d| ≤ qn dn, so the two sums are within
// 2 γ_n qn dn. beta is twice that, plus 2^-51 |f| for the rounding of
// f ± beta. Where f − beta and f + beta round to the same float32, the
// sequential sum, which lies between them, rounds to it too, since
// rounding is monotone; elsewhere the sum is taken sequentially. qn and dn
// must bound the lengths of q and d.
func scoreOf(q, d []float32, qn, dn float64) float32 {
	f := vec.Dot(q, d)
	beta := 4*float64(len(q))*0x1p-53*qn*dn + 0x1p-51*math.Abs(f)
	if s := float32(f - beta); s == float32(f+beta) {
		return max((1+s)/2, 0)
	}
	return score(q, d)
}

// length bounds the length of v from above: the square root of the sum of
// squares, raised by 2^-20 against its rounding error.
func length(v []float32) float64 {
	var s float64
	for _, a := range v {
		s += float64(float64(a) * float64(a))
	}
	return math.Sqrt(s) * (1 + 0x1p-20)
}

// rowBound bounds the length of every row, computed once.
func (x *Index) rowBound() float64 {
	x.normOnce.Do(func() {
		d := len(x.Vecs) / max(len(x.IDs), 1)
		for i := range x.IDs {
			x.maxNorm = max(x.maxNorm, length(x.Vecs[i*d:(i+1)*d]))
		}
	})
	return x.maxNorm
}

// byScore orders hits by score, then document ID ascending, as Anserini's
// FlatDenseSearcher sorts them.
func byScore(a, b eval.Hit) int {
	return cmp.Or(cmp.Compare(b.Score, a.Score), strings.Compare(a.DocID, b.DocID))
}

// hit scores document i for q, whose length qn bounds; the rows are as
// wide as the vectors are long per ID.
func (x *Index) hit(q []float32, qn float64, i int) eval.Hit {
	d := len(x.Vecs) / len(x.IDs)
	return eval.Hit{DocID: x.IDs[i], Score: float64(scoreOf(q, x.Vecs[i*d:(i+1)*d], qn, x.rowBound()))}
}

// Search scores every document and returns the top k, with the scores as
// they are: Anserini's flat dense search does not adjust ties (D011).
func (x *Index) Search(q []float32, k int) []eval.Hit {
	hits := make([]eval.Hit, len(x.IDs))
	qn := length(q)
	for i := range hits {
		hits[i] = x.hit(q, qn, i)
	}
	slices.SortFunc(hits, byScore)
	return slices.Clone(hits[:min(k, len(hits))])
}

// GraphConfig is recserve's default graph (internal/shard/set.go at
// c802a68); one inserting goroutine builds the same graph every time.
var GraphConfig = hnsw.Config{M: 16, EfConstruction: 200, Seed: 1, Workers: 1}

// EFs are the ef values of the approximate runs, the default list of
// recserve's cmd/annbench at c802a68.
var EFs = []int{10, 20, 40, 80, 120, 200, 400, 800}

// StudyEFs is the ef grid of the study (docs/PREREGISTRATION.md, Section 6):
// every integer from 10 to 60, then 70 to 1000 in the registered steps; 65
// values, EFs among them.
var StudyEFs = func() []int {
	var efs []int
	for ef := 10; ef <= 60; ef++ {
		efs = append(efs, ef)
	}
	return append(efs, 70, 80, 90, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000)
}()

// GraphDepth is the number of hits of the approximate run at ef: 10 below
// ef 100, else 100, as the graph searches layer 0 with max(ef, k).
func GraphDepth(ef int) int {
	if ef < 100 {
		return 10
	}
	return 100
}

// SearchGraph returns the k documents that the HNSW graph g, built over
// x.Vecs, finds for q at ef, scored and ordered as Search scores and orders
// them (D014). The document whose ID is skip is not returned.
func (x *Index) SearchGraph(g *hnsw.Index, q []float32, k, ef int, skip string) []eval.Hit {
	found := g.Search(q, k, ef, func(i int32) bool { return x.IDs[i] == skip })
	hits := make([]eval.Hit, len(found))
	qn := length(q)
	for r, h := range found {
		hits[r] = x.hit(q, qn, int(h.ID))
	}
	slices.SortFunc(hits, byScore)
	return hits
}
