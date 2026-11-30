package dense

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/sHyanorn/vecindex/hnsw"
	"github.com/sHyanorn/vecindex/vec"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// Code is how a graph search scores the nodes it visits: by the float32
// rows, by their int8 codes (D036) or by their binary codes (D037).
type Code string

const (
	Float32 Code = "float32"
	Int8    Code = "int8"
	Binary  Code = "binary"
)

// ParseCode returns the code named s.
func ParseCode(s string) (Code, error) {
	switch c := Code(s); c {
	case Float32, Int8, Binary:
		return c, nil
	}
	return "", fmt.Errorf("code %q, want float32, int8 or binary", s)
}

// Codes holds the int8 and binary codes of an index's rows, row i of each
// for row i of the vectors.
type Codes struct {
	Range vec.Int8 // per dimension the smallest and largest value over the rows
	Int8  []int8   // dim codes per row
	Bits  []uint64 // vec.Words(dim) words per row
}

// Encode fits the int8 range on the rows of vecs, dim values each, and
// codes every row both ways.
func Encode(vecs []float32, dim int) (*Codes, error) {
	r, err := vec.FitInt8(vecs, dim)
	if err != nil {
		return nil, err
	}
	n, w := len(vecs)/dim, vec.Words(dim)
	c := &Codes{Range: r, Int8: make([]int8, n*dim), Bits: make([]uint64, n*w)}
	for i := range n {
		row := vecs[i*dim : (i+1)*dim]
		r.Encode(row, c.Int8[i*dim:(i+1)*dim])
		vec.SignBits(row, c.Bits[i*w:(i+1)*w])
	}
	return c, nil
}

// distance returns the distance of the graph search with code for q.
func (c *Codes) distance(code Code, q []float32) func(int32) float32 {
	dim := len(q)
	switch code {
	case Int8:
		v := make([]int16, dim)
		c.Range.Query(q, v)
		return func(i int32) float32 {
			return -float32(vec.DotInt8(c.Int8[int(i)*dim:(int(i)+1)*dim], v))
		}
	case Binary:
		w := vec.Words(dim)
		b := make([]uint64, w)
		vec.SignBits(q, b)
		return func(i int32) float32 {
			return float32(vec.Hamming(b, c.Bits[int(i)*w:(int(i)+1)*w]))
		}
	}
	panic(fmt.Sprintf("dense: no distance for code %q", code))
}

// codedMutation breaks SearchCoded on purpose, for the tests of SPEC §7's
// criterion 3 and of the search at small ef.
type codedMutation struct {
	noRescore bool // the top k by code distance, not by score
	rescoreK  bool // rescore only the k nearest by code distance
	tieByNode bool // ties by row, not by document ID
	flipSign  bool // the code distance negated: far taken for near
}

// SearchCoded returns the k documents that the graph g finds for q at ef
// with code, int8 or binary: the max(ef, k) nodes of the graph's result
// list, each scored as Search scores it, ordered as Search orders them
// (D038). The document whose ID is skip is not returned. With ef at least
// the number of documents and every one reachable from where the layer-0
// search starts, these are Search's top k.
func (x *Index) SearchCoded(g *hnsw.Index, c *Codes, code Code, q []float32, k, ef int, skip string) []eval.Hit {
	return x.searchCoded(g, c, code, q, k, ef, skip, codedMutation{})
}

func (x *Index) searchCoded(g *hnsw.Index, c *Codes, code Code, q []float32, k, ef int, skip string, mut codedMutation) []eval.Hit {
	dist := c.distance(code, q)
	if mut.flipSign {
		near := dist
		dist = func(i int32) float32 { return -near(i) }
	}
	found := g.SearchFunc(dist, max(ef, k), func(i int32) bool { return x.IDs[i] == skip })
	if mut.noRescore || mut.rescoreK {
		found = found[:min(k, len(found))]
	}
	type scored struct {
		eval.Hit
		row int32
	}
	hits := make([]scored, len(found))
	for r, h := range found {
		hits[r] = scored{x.hit(q, int(h.ID)), h.ID}
	}
	switch {
	case mut.noRescore:
	case mut.tieByNode:
		slices.SortFunc(hits, func(a, b scored) int { return cmp.Or(cmp.Compare(b.Score, a.Score), cmp.Compare(a.row, b.row)) })
	default:
		slices.SortFunc(hits, func(a, b scored) int { return byScore(a.Hit, b.Hit) })
	}
	out := make([]eval.Hit, min(k, len(hits)))
	for r := range out {
		out[r] = hits[r].Hit
	}
	return out
}
