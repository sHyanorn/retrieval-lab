package sparse

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/topcheck"
)

var words = strings.Fields("cat dog bird fish zebra lion tiger whale shark eagle horse mouse snake frog bear wolf fox deer goat sheep the and of")

func randomCorpus(r *rand.Rand, n int) []beir.Doc {
	docs := make([]beir.Doc, n)
	for i := range docs {
		var b strings.Builder
		for range 1 + r.IntN(60) {
			b.WriteString(words[r.IntN(len(words))] + " ")
		}
		docs[i] = beir.Doc{ID: fmt.Sprintf("d%03d", i), Title: words[r.IntN(len(words))], Text: b.String()}
	}
	return docs
}

func build(t *testing.T, docs []beir.Doc) *bm25.Index {
	t.Helper()
	x, err := bm25.Build(filepath.Join(t.TempDir(), "idx"), func(fn func(beir.Doc) error) error {
		for _, d := range docs {
			if err := fn(d); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { x.Close() }) //nolint:errcheck // test cleanup
	return x
}

// The exact sparse search ranks as BM25 flat does: on random corpora, its
// top 10 is BM25's, swaps within 4 float32 steps of its scores aside, and
// for queries without a repeated term its scores, rounded as BM25 flat's
// run rounds them, are BM25's.
func TestSearchIsBM25(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for c := range 5 {
		docs := randomCorpus(r, 400)
		x := build(t, docs)
		rows := make([]string, len(docs))
		for i, d := range docs {
			rows[len(docs)-1-i] = d.ID // rows in another order than indexing
		}
		vecs, terms, err := Docs(x, rows)
		if err != nil {
			t.Fatal(err)
		}
		p, err := Invert(vecs, rows)
		if err != nil {
			t.Fatal(err)
		}
		ix := NewIndexer(terms)
		ref, got := eval.Run{}, eval.Run{}
		for q := range 60 {
			var b strings.Builder
			for range 1 + r.IntN(5) {
				b.WriteString(words[r.IntN(len(words))] + " ")
			}
			qid := fmt.Sprintf("q%d", q)
			text := b.String()
			want, err := x.Search(text, 10)
			if err != nil {
				t.Fatal(err)
			}
			hits := p.Search(ix.Query(x, text), 1000)
			ref[qid], got[qid] = hits, want
			repeated := false
			for _, n := range x.QueryTerms(text) {
				repeated = repeated || n > 1
			}
			if !repeated && len(want) > 0 {
				s := make([]float32, min(10, len(hits)))
				for i := range s {
					s[i] = float32(hits[i].Score)
				}
				adjusted := adjust(s)
				for i, h := range want {
					if h.DocID != hits[i].DocID || float32(h.Score) != adjusted[i] {
						t.Fatalf("corpus %d %q rank %d: BM25 %v, sparse %v (%v)", c, text, i+1, h, hits[i], adjusted[i])
					}
				}
			}
		}
		if res := topcheck.Check(ref, got, 4); !res.Passed() {
			t.Fatalf("corpus %d: %+v", c, res)
		}
	}
}

// adjust is BM25 flat's tie adjustment of scores in rank order, as
// internal/bm25 applies it.
func adjust(s []float32) []float32 {
	out := make([]float32, len(s))
	dup := 0
	for i := range s {
		out[i] = float32(math.Round(float64(s[i])*1e4) / 1e4)
		if i == 0 || out[i-1]-out[i] > 1e-4 {
			dup = 0
		} else {
			dup++
			out[i] -= float32(1e-6 * float32(dup))
		}
	}
	return out
}

// A document vector holds each of its terms once, indices ascending, and a
// query's values are its term counts.
func TestVectors(t *testing.T) {
	docs := []beir.Doc{{ID: "a", Title: "Cat", Text: "cat dog"}, {ID: "b", Text: "fish and the cat"}, {ID: "c", Text: "the"}}
	x := build(t, docs)
	vecs, terms, err := Docs(x, []string{"c", "a", "b", "z"})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(terms, []string{"cat", "dog", "fish"}) {
		t.Fatalf("terms %q", terms)
	}
	if len(vecs[0].Indices) != 0 || len(vecs[3].Indices) != 0 {
		t.Fatalf("stop words only and a missing row: %+v %+v", vecs[0], vecs[3])
	}
	if !reflect.DeepEqual(vecs[1].Indices, []uint32{0, 1}) || !reflect.DeepEqual(vecs[2].Indices, []uint32{0, 2}) {
		t.Fatalf("indices %v %v", vecs[1].Indices, vecs[2].Indices)
	}
	q := NewIndexer(terms).Query(x, "fish cats cat unicorn the")
	if !reflect.DeepEqual(q, Vector{[]uint32{0, 2}, []float32{2, 1}}) {
		t.Fatalf("query %+v", q)
	}
	if _, _, err := Docs(x, []string{"a", "c"}); err == nil {
		t.Fatal("a document of the index missing from the rows: no error")
	}
	if _, _, err := Docs(x, []string{"a", "b", "c", "a"}); err == nil {
		t.Fatal("a row twice: no error")
	}
}

func TestWriteRead(t *testing.T) {
	docs := []Vector{{[]uint32{1, 5}, []float32{0.5, 2}}, {}, {[]uint32{7}, []float32{-1}}}
	var b bytes.Buffer
	if err := Write(&b, docs); err != nil {
		t.Fatal(err)
	}
	raw := b.Bytes()
	got, err := Read(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	for i := range docs {
		if len(docs[i].Indices) == 0 && len(got[i].Indices) == 0 {
			continue
		}
		if !reflect.DeepEqual(got[i], docs[i]) {
			t.Fatalf("row %d: %+v, want %+v", i, got[i], docs[i])
		}
	}
	if _, err := Read(bytes.NewReader(raw[:len(raw)-1])); err == nil {
		t.Fatal("a cut file: no error")
	}
	if _, err := Read(bytes.NewReader(append(raw, 0))); err == nil {
		t.Fatal("a byte too many: no error")
	}
}

func TestCutTies(t *testing.T) {
	// Scores in float32 steps: 3, then 2 twice, 2 plus 3 steps below, 2 plus
	// 5 steps below, then 1.
	below := func(n int) float64 { return float64(math.Float32frombits(math.Float32bits(2) - uint32(n))) }
	hits := []eval.Hit{{DocID: "a", Score: 3}, {DocID: "b", Score: 2}, {DocID: "c", Score: 2}, {DocID: "d", Score: below(3)}, {DocID: "e", Score: below(5)}, {DocID: "f", Score: 1}}
	for _, c := range []struct{ k, ulps, want int }{
		{0, 0, 0}, {-1, 4, 0}, {1, 0, 1}, {1, 4, 1}, {2, 0, 3}, {3, 0, 3}, {2, 4, 4}, {3, 4, 4}, {4, 4, 5}, {4, 2, 5}, {4, 1, 4},
		{2, 5, 5}, {5, 0, 5}, {6, 4, 6}, {9, 0, 6},
	} {
		if got := CutTies(hits, c.k, c.ulps); got != c.want {
			t.Errorf("k %d, ulps %d: %d hits, want %d", c.k, c.ulps, got, c.want)
		}
	}
	if got := CutTies(nil, 3, 4); got != 0 {
		t.Errorf("no hits: %d", got)
	}
}

func TestSearchKeepsTies(t *testing.T) {
	// One document of a higher value, four of 1 and one 4 float32 steps
	// below 1, all in one term.
	near := math.Float32frombits(math.Float32bits(1) - 4)
	docs := []Vector{{Indices: []uint32{7}, Values: []float32{1}}, {Indices: []uint32{7}, Values: []float32{2}}}
	for range 3 {
		docs = append(docs, Vector{Indices: []uint32{7}, Values: []float32{1}})
	}
	docs = append(docs, Vector{Indices: []uint32{7}, Values: []float32{near}})
	ids := []string{"d0", "d1", "d2", "d3", "d4", "d5"}
	p, err := Invert(docs, ids)
	if err != nil {
		t.Fatal(err)
	}
	q := Vector{Indices: []uint32{7}, Values: []float32{1}}
	for _, c := range []struct{ k, ulps, want int }{{2, 0, 5}, {2, 4, 6}, {2, 3, 5}, {1, 4, 1}} {
		hits := p.SearchTies(q, c.k, c.ulps)
		if len(hits) != c.want || hits[0].DocID != "d1" {
			t.Errorf("k %d, ulps %d: %v, want %d hits from d1", c.k, c.ulps, hits, c.want)
		}
	}
	if hits := p.Search(q, 2); len(hits) != 5 || hits[1].DocID != "d0" || hits[4].DocID != "d4" {
		t.Errorf("Search k 2: %v, want d1, then d0 and d2 to d4", hits)
	}
}
