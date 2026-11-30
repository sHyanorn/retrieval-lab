package dense

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/sHyanorn/vecindex/hnsw"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// tieIndex returns rows of 16 values in multiples of 1/16, so that every
// inner product with a query of such values is exact and equal products
// tie exactly, many of them at any rank. The IDs run against the rows:
// row i is document n - 1 - i, so ordering ties by row is the reverse of
// ordering them by ID. Codes lose the differences of 1/256 between the
// products: int8's buckets are 1/255 of a dimension's range wide.
func tieIndex(n int, r *rand.Rand) (*Index, *hnsw.Index, *Codes, error) {
	const dim = 16
	x := &Index{}
	for i := range n {
		for range dim {
			x.Vecs = append(x.Vecs, float32(r.IntN(9)-4)/16)
		}
		x.IDs = append(x.IDs, fmt.Sprintf("d%04d", n-1-i))
	}
	g, err := hnsw.Build(x.Vecs, dim, GraphConfig)
	if err != nil {
		return nil, nil, nil, err
	}
	c, err := Encode(x.Vecs, dim)
	return x, g, c, err
}

// checkExact is SPEC §7's criterion 3 on one graph: at ef equal to the
// number of documents, int8 and binary searches return Search's top k, the
// same documents with the same scores in the same order. k runs over 1, 10
// and, for each query, a rank inside a group of exact ties. It also returns
// whether the codes alone, without rescoring, would have missed for some
// query, and whether some k fell inside a tie, so that a pass means
// something.
func checkExact(x *Index, g *hnsw.Index, c *Codes, queries [][]float32, mut codedMutation) (codesMiss, tieCut bool, err error) {
	n := len(x.IDs)
	for qi, q := range queries {
		all := x.Search(q, n)
		ks := []int{1, 10}
		for r := 2; r < n; r++ {
			if all[r-1].Score == all[r].Score {
				ks, tieCut = append(ks, r), true
				break
			}
		}
		for _, code := range []Code{Int8, Binary} {
			for _, k := range ks {
				want := all[:k]
				if got := x.searchCoded(g, c, code, q, k, n, "", mut); !slices.Equal(got, want) {
					return codesMiss, tieCut, fmt.Errorf("query %d, %s, k %d: %v, want %v", qi, code, k, got, want)
				}
				byCode := x.searchCoded(g, c, code, q, k, n, "", codedMutation{noRescore: true})
				codesMiss = codesMiss || !slices.Equal(byCode, want)
			}
			skip := all[0].DocID
			want := slices.DeleteFunc(slices.Clone(all), func(h eval.Hit) bool { return h.DocID == skip })[:10]
			if got := x.searchCoded(g, c, code, q, 10, n, skip, mut); !slices.Equal(got, want) {
				return codesMiss, tieCut, fmt.Errorf("query %d, %s, %s skipped: %v, want %v", qi, code, skip, got, want)
			}
		}
	}
	return codesMiss, tieCut, nil
}

func TestCodedSearchIsExactAtEfN(t *testing.T) {
	r := rand.New(rand.NewPCG(10, 10))
	x, g, c, err := tieIndex(400, r)
	if err != nil {
		t.Fatal(err)
	}
	if !g.StronglyConnected() {
		t.Fatal("precondition: the graph is not strongly connected on layer 0")
	}
	var queries [][]float32
	for range 20 {
		q := make([]float32, 16)
		for j := range q {
			q[j] = float32(r.IntN(9)-4) / 16
		}
		queries = append(queries, q)
	}
	codesMiss, tieCut, err := checkExact(x, g, c, queries, codedMutation{})
	if err != nil {
		t.Fatal(err)
	}
	if !codesMiss || !tieCut {
		t.Fatalf("the data do not test the rescoring: codes alone miss %v, a k inside a tie %v", codesMiss, tieCut)
	}
	for name, mut := range map[string]codedMutation{
		"no rescoring":           {noRescore: true},
		"only k rescored":        {rescoreK: true},
		"ties by row, not by ID": {tieByNode: true},
	} {
		if _, _, err := checkExact(x, g, c, queries, mut); err == nil {
			t.Errorf("broken search %q passes", name)
		}
	}
}

// gaussRows returns n rows of dim values, each a Gaussian draw scaled to
// length 1, as the models' vectors are.
func gaussRows(r *rand.Rand, n, dim int) []float32 {
	v := make([]float32, n*dim)
	for i := range n {
		row := v[i*dim : (i+1)*dim]
		var s float64
		for j := range row {
			row[j] = float32(r.NormFloat64())
			s += float64(row[j]) * float64(row[j])
		}
		for j := range row {
			row[j] = float32(float64(row[j]) / math.Sqrt(s))
		}
	}
	return v
}

// recallAt10 is the share of Search's top 10 that the coded search at ef
// returns in its top 10, over queries.
func recallAt10(x *Index, g *hnsw.Index, c *Codes, code Code, queries [][]float32, ef int, mut codedMutation) float64 {
	found := 0
	for _, q := range queries {
		want := map[string]bool{}
		for _, h := range x.Search(q, 10) {
			want[h.DocID] = true
		}
		for _, h := range x.searchCoded(g, c, code, q, 10, ef, "", mut) {
			if want[h.DocID] {
				found++
			}
		}
	}
	return float64(found) / float64(10*len(queries))
}

// minRecall40 is the least recall@10 at ef 40 of TestCodedSearchFindsNeighboursAtSmallEf.
// A search that the code does not steer toward the query rescores 40
// candidates of 1,000 and holds each of the top 10 with chance about
// 40/1,000 = 0.04; one steered away from it, about 0. int8 keeps each
// dimension to 1/255 of its range and should order almost as float32 does:
// 0.8, against 0.970 measured when the test was written (float32's own
// graph search, 0.972). Binary keeps one bit of each of 64 dimensions:
// 0.25, six times chance and half the 0.492 measured.
var minRecall40 = map[Code]float64{Int8: 0.8, Binary: 0.25}

// Below ef = n the code distance steers the search, which the test at ef = n
// cannot see: there every reachable node is rescored, whatever the distance.
// A distance of the wrong sign, or codes that are not the rows' (encoded
// before the build arranged the rows, here with the non-zero seed 3), must
// fall below the bound, and the right search must not.
func TestCodedSearchFindsNeighboursAtSmallEf(t *testing.T) {
	const n, dim, ef = 1000, 64, 40
	r := rand.New(rand.NewPCG(13, 13))
	x := &Index{Vecs: gaussRows(r, n, dim)}
	for i := range n {
		x.IDs = append(x.IDs, fmt.Sprintf("d%04d", i))
	}
	before, err := Encode(x.Vecs, dim)
	if err != nil {
		t.Fatal(err)
	}
	g, err := x.BuildGraph(GraphConfig.M, GraphConfig.EfConstruction, 3)
	if err != nil {
		t.Fatal(err)
	}
	c, err := Encode(x.Vecs, dim)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(before.Int8, c.Int8) {
		t.Fatal("precondition: seed 3 left the rows in corpus order")
	}
	qs := gaussRows(r, 50, dim)
	var queries [][]float32
	for i := range 50 {
		queries = append(queries, qs[i*dim:(i+1)*dim])
	}
	found := 0
	for _, q := range queries {
		want := map[string]bool{}
		for _, h := range x.Search(q, 10) {
			want[h.DocID] = true
		}
		for _, h := range x.SearchGraph(g, q, 10, ef, "") {
			if want[h.DocID] {
				found++
			}
		}
	}
	t.Logf("float32 graph search, ef %d: recall@10 %.3f", ef, float64(found)/float64(10*len(queries)))
	for _, code := range []Code{Int8, Binary} {
		bound := minRecall40[code]
		if got := recallAt10(x, g, c, code, queries, ef, codedMutation{}); got < bound {
			t.Errorf("%s, ef %d: recall@10 %.3f, below %v", code, ef, got, bound)
		} else {
			t.Logf("%s, ef %d: recall@10 %.3f", code, ef, got)
		}
		if got := recallAt10(x, g, c, code, queries, ef, codedMutation{flipSign: true}); got >= bound {
			t.Errorf("%s, sign flipped: recall@10 %.3f, not below %v", code, got, bound)
		}
		if got := recallAt10(x, g, before, code, queries, ef, codedMutation{}); got >= bound {
			t.Errorf("%s, codes encoded before the build: recall@10 %.3f, not below %v", code, got, bound)
		}
	}
}

func TestEncodeCodesEveryRow(t *testing.T) {
	// Steps 1/128 and 1/256: the zeros code exactly as 0.
	vecs := []float32{-1, 0.49609375, 0.9921875, -0.5, 0, 0}
	c, err := Encode(vecs, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c.Int8, []int8{-128, 127, 127, -128, 0, 0}) || !slices.Equal(c.Bits, []uint64{0b10, 0b01, 0b00}) {
		t.Fatalf("codes %v, bits %v", c.Int8, c.Bits)
	}
	if _, err := ParseCode("int4"); err == nil {
		t.Fatal("ParseCode accepted int4")
	}
}
