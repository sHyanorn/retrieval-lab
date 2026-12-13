package qdrant

import (
	"cmp"
	"context"
	"fmt"
	"math/rand/v2"
	"net/http"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/sparse"
	"github.com/sHyanorn/retrieval-lab/internal/topcheck"
)

// TestServer runs against the Qdrant server at QDRANT_URL and is skipped
// without one. On random points it checks D060's exact searches, dense and
// sparse, against exhaustive scoring here, HNSW at ef equal to the number of
// points, and the hybrid search against RRF of the two exact lists with
// D015's 1 / (60 + rank).
func TestServer(t *testing.T) {
	url := os.Getenv("QDRANT_URL")
	if url == "" {
		t.Skip("QDRANT_URL not set")
	}
	const n, dim, nq, vocab = 3000, 16, 30, 200
	r := rand.New(rand.NewPCG(3, 4))
	vecs := make([]float32, n*dim)
	for i := range vecs {
		vecs[i] = float32(r.NormFloat64())
	}
	docs := make([]sparse.Vector, n)
	ids := make(Points, n)
	for i := range docs {
		ids[i] = fmt.Sprintf("d%05d", i)
		for t := uint32(0); t < vocab; t++ {
			if r.IntN(20) == 0 {
				docs[i].Indices = append(docs[i].Indices, t)
				docs[i].Values = append(docs[i].Values, float32(r.Float64()*3))
			}
		}
	}
	c := Client{URL: url, HTTP: &http.Client{Timeout: time.Minute}}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	name := "rl-test"
	if err := c.Create(ctx, name, Collection{Dim: dim, Code: Float32, Sparse: true, IndexingThreshold: 1}, 2); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Do(context.Background(), http.MethodDelete, "/collections/"+name, nil, nil) }) //nolint:errcheck // cleanup
	for lo := 0; lo < n; lo += 500 {
		var pts []Point
		for i := lo; i < min(lo+500, n); i++ {
			pts = append(pts, Point{Row: i, Vector: vecs[i*dim : (i+1)*dim], Sparse: &docs[i]})
		}
		if err := c.Upsert(ctx, name, pts); err != nil {
			t.Fatal(err)
		}
	}
	if _, ix, err := c.Wait(ctx, name, n, true, 200*time.Millisecond); err != nil || ix["hnsw"] != n {
		t.Fatalf("index %v: %v", ix, err)
	}
	inv, err := sparse.Invert(docs, ids)
	if err != nil {
		t.Fatal(err)
	}
	ref := map[string]eval.Run{"dense": {}, "sparse": {}, "hybrid": {}}
	got := map[string]eval.Run{"dense": {}, "sparse": {}, "hybrid": {}, "hnsw": {}}
	for q := range nq {
		qid := fmt.Sprintf("q%02d", q)
		qv := make([]float32, dim)
		for i := range qv {
			qv[i] = float32(r.NormFloat64())
		}
		var qs sparse.Vector
		for t := uint32(0); t < vocab; t += uint32(1 + r.IntN(40)) {
			qs.Indices = append(qs.Indices, t)
			qs.Values = append(qs.Values, float32(1+r.IntN(2)))
		}
		denseRef := exactDense(vecs, dim, ids, qv)
		sparseRef := inv.Search(qs, n)
		ref["dense"][qid] = denseRef
		ref["sparse"][qid] = sparseRef
		ref["hybrid"][qid] = rrf(denseRef[:100], sparseRef[:min(100, len(sparseRef))])
		for mode, s := range map[string]Search{
			"dense":  {Vector: qv, K: 10, Mode: "dense", Exact: true},
			"hnsw":   {Vector: qv, K: 10, Mode: "dense", EF: n},
			"sparse": {Sparse: qs, K: 10, Mode: "sparse"},
			"hybrid": {Vector: qv, Sparse: qs, K: 10, Mode: "hybrid", Exact: true, BM25Depth: 100, DenseDepth: 100},
		} {
			hs, err := c.Query(ctx, name, s)
			if err != nil {
				t.Fatalf("%s: %v", mode, err)
			}
			if got[mode][qid], err = ids.Hits(hs); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, c := range []struct {
		mode, refMode string
		ulps          int
	}{{"dense", "dense", 4}, {"hnsw", "dense", 4}, {"sparse", "sparse", 4}, {"hybrid", "hybrid", 4}} {
		if res := topcheck.Check(ref[c.refMode], got[c.mode], c.ulps); !res.Passed() {
			t.Errorf("%s: %+v", c.mode, res)
		}
	}
}

func exactDense(vecs []float32, dim int, ids []string, q []float32) []eval.Hit {
	hits := make([]eval.Hit, len(ids))
	for i := range ids {
		var s float64
		for j := range q {
			s += float64(q[j]) * float64(vecs[i*dim+j])
		}
		hits[i] = eval.Hit{DocID: ids[i], Score: float64(float32(s))}
	}
	slices.SortFunc(hits, byScore)
	return hits
}

func byScore(a, b eval.Hit) int {
	return cmp.Or(cmp.Compare(b.Score, a.Score), cmp.Compare(a.DocID, b.DocID))
}

// rrf fuses runs by D015's 1 / (60 + rank), ranks from 1.
func rrf(runs ...[]eval.Hit) []eval.Hit {
	sum := map[string]float64{}
	for _, run := range runs {
		for i, h := range run {
			sum[h.DocID] += 1 / float64(60+i+1)
		}
	}
	out := make([]eval.Hit, 0, len(sum))
	for id, s := range sum {
		out = append(out, eval.Hit{DocID: id, Score: float64(float32(s))})
	}
	slices.SortFunc(out, byScore)
	return out
}
