// Package sparse holds BM25 flat as sparse vectors (D027): a document's
// vector maps each of its terms to the score that term adds to it in a
// clause of boost 1, and a query's maps each of its terms to its count, so
// that their dot product is the document's BM25 score up to rounding. Qdrant
// searches these vectors in the comparison of hybrid retrieval; the exact
// search here is the reference its sparse search is checked against.
package sparse

import (
	"bufio"
	"cmp"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/topcheck"
)

// Vector is a sparse vector, its indices ascending.
type Vector struct {
	Indices []uint32  `json:"indices"`
	Values  []float32 `json:"values"`
}

// Docs returns the vector of each document of rows, in that order, and the
// terms, whose positions are the indices. A document of rows the index does
// not hold gets an empty vector; a document the index holds that rows does
// not name is an error.
func Docs(x *bm25.Index, rows []string) ([]Vector, []string, error) {
	terms, err := x.Terms()
	if err != nil {
		return nil, nil, err
	}
	if len(terms) > math.MaxUint32 {
		return nil, nil, fmt.Errorf("%d terms, more than a uint32 index holds", len(terms))
	}
	row := make(map[string]int, len(rows))
	for i, id := range rows {
		if _, dup := row[id]; dup {
			return nil, nil, fmt.Errorf("document %q twice in the rows", id)
		}
		row[id] = i
	}
	docs := make([]Vector, len(rows))
	// Terms ascend, so every vector's indices ascend as they are appended.
	for t, term := range terms {
		err := x.Contributions(term, func(id string, v float32) error {
			i, ok := row[id]
			if !ok {
				return fmt.Errorf("document %q of the index is not in the rows", id)
			}
			docs[i].Indices = append(docs[i].Indices, uint32(t))
			docs[i].Values = append(docs[i].Values, v)
			return nil
		})
		if err != nil {
			return nil, nil, err
		}
	}
	return docs, terms, nil
}

// Indexer maps terms to their indices.
type Indexer map[string]uint32

// NewIndexer returns the indices of terms.
func NewIndexer(terms []string) Indexer {
	m := make(Indexer, len(terms))
	for i, t := range terms {
		m[t] = uint32(i)
	}
	return m
}

// Query returns the vector of query: each analyzed term's count, terms the
// index does not hold left out.
func (ix Indexer) Query(x *bm25.Index, query string) Vector {
	var v Vector
	counts := x.QueryTerms(query)
	for t, n := range counts {
		if i, ok := ix[t]; ok {
			v.Indices = append(v.Indices, i)
			v.Values = append(v.Values, float32(n))
		}
	}
	sortVector(&v)
	return v
}

func sortVector(v *Vector) {
	order := make([]int, len(v.Indices))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int { return cmp.Compare(v.Indices[a], v.Indices[b]) })
	idx := make([]uint32, len(order))
	val := make([]float32, len(order))
	for i, o := range order {
		idx[i], val[i] = v.Indices[o], v.Values[o]
	}
	v.Indices, v.Values = idx, val
}

// Postings is the inverted form of document vectors, for exact search.
type Postings struct {
	ids   []string
	lists map[uint32][]posting
}

type posting struct {
	row int32
	v   float32
}

// Invert returns the postings of docs, whose rows ids names.
func Invert(docs []Vector, ids []string) (*Postings, error) {
	if len(docs) != len(ids) {
		return nil, fmt.Errorf("%d vectors and %d IDs", len(docs), len(ids))
	}
	if len(docs) > math.MaxInt32 {
		return nil, fmt.Errorf("%d documents, more than an int32 row holds", len(docs))
	}
	p := &Postings{ids: ids, lists: map[uint32][]posting{}}
	for r, d := range docs {
		for j, t := range d.Indices {
			p.lists[t] = append(p.lists[t], posting{int32(r), d.Values[j]})
		}
	}
	return p, nil
}

// Search returns the top k documents for q by their dot product with it,
// summed in float64 and rounded to float32, ordered by that score and then
// document ID ascending, as BM25 flat orders its hits before it adjusts
// ties. Documents that share no term with q are left out. After the kth
// document come all further documents of its score (CutTies with no
// tolerance).
func (p *Postings) Search(q Vector, k int) []eval.Hit { return p.SearchTies(q, k, 0) }

// SearchTies is Search, keeping after the kth document every further
// document whose score lies within ulps float32 steps of the kth's, so that
// a check of a comparator's list to depth k with that tolerance never meets
// a document the reference cut off (D061).
func (p *Postings) SearchTies(q Vector, k, ulps int) []eval.Hit {
	sum := map[int32]float64{}
	for j, t := range q.Indices {
		w := float64(q.Values[j])
		for _, e := range p.lists[t] {
			sum[e.row] += w * float64(e.v)
		}
	}
	hits := make([]eval.Hit, 0, len(sum))
	for r, s := range sum {
		hits = append(hits, eval.Hit{DocID: p.ids[r], Score: float64(float32(s))})
	}
	slices.SortFunc(hits, func(a, b eval.Hit) int {
		return cmp.Or(cmp.Compare(b.Score, a.Score), strings.Compare(a.DocID, b.DocID))
	})
	return hits[:CutTies(hits, k, ulps)]
}

// CutTies returns the number of hits to keep for a top k: k, or more while
// the hits after the kth have the kth's score or, with ulps above 0, a
// score within ulps float32 steps of it (topcheck.Steps); all when there are
// no more than k. hits are ordered by score, best first.
func CutTies(hits []eval.Hit, k, ulps int) int {
	if k <= 0 || len(hits) == 0 {
		return 0
	}
	n := min(k, len(hits))
	last := hits[n-1].Score
	for n < len(hits) && (hits[n].Score == last || ulps > 0 && topcheck.Steps(hits[n].Score, last) <= ulps) {
		n++
	}
	return n
}

// The file of document vectors: little-endian, the number of rows as a
// uint64, then for each row the number of its entries as a uint32, its
// indices as uint32 and its values as float32.

// Write writes docs to w.
func Write(w io.Writer, docs []Vector) error {
	bw := bufio.NewWriter(w)
	if err := binary.Write(bw, binary.LittleEndian, uint64(len(docs))); err != nil {
		return err
	}
	for _, d := range docs {
		if len(d.Indices) != len(d.Values) {
			return fmt.Errorf("a vector of %d indices and %d values", len(d.Indices), len(d.Values))
		}
		if err := binary.Write(bw, binary.LittleEndian, uint32(len(d.Indices))); err != nil {
			return err
		}
		if err := binary.Write(bw, binary.LittleEndian, d.Indices); err != nil {
			return err
		}
		if err := binary.Write(bw, binary.LittleEndian, d.Values); err != nil {
			return err
		}
	}
	return bw.Flush()
}

// Read reads what Write wrote.
func Read(r io.Reader) ([]Vector, error) {
	br := bufio.NewReader(r)
	var n uint64
	if err := binary.Read(br, binary.LittleEndian, &n); err != nil {
		return nil, err
	}
	if n > math.MaxInt32 {
		return nil, fmt.Errorf("%d rows, more than this reader takes", n)
	}
	docs := make([]Vector, n)
	for i := range docs {
		var m uint32
		if err := binary.Read(br, binary.LittleEndian, &m); err != nil {
			return nil, fmt.Errorf("row %d: %w", i, err)
		}
		if m > 1<<24 {
			return nil, fmt.Errorf("row %d: %d entries", i, m)
		}
		docs[i] = Vector{make([]uint32, m), make([]float32, m)}
		if err := binary.Read(br, binary.LittleEndian, docs[i].Indices); err != nil {
			return nil, fmt.Errorf("row %d: %w", i, err)
		}
		if err := binary.Read(br, binary.LittleEndian, docs[i].Values); err != nil {
			return nil, fmt.Errorf("row %d: %w", i, err)
		}
	}
	if _, err := br.ReadByte(); err != io.EOF {
		return nil, fmt.Errorf("bytes after the %d rows", n)
	}
	return docs, nil
}
