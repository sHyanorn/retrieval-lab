package main

import (
	"context"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

// TestStub sends a request through serve.Client: the response must decode
// with its k hits.
func TestStub(t *testing.T) {
	body, err := response(10)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(handler(body))
	defer srv.Close()
	c := serve.Client{URL: srv.URL, HTTP: http.DefaultClient}
	resp, status, err := c.SearchContext(context.Background(), serve.Request{Query: "q", Vector: make([]float32, 768), K: 10, Mode: "dense"})
	if err != nil || status != http.StatusOK || len(resp.Hits) != 10 {
		t.Fatalf("status %d, %d hits, error %v: want 200 and 10 hits", status, len(resp.Hits), err)
	}
	res, err := http.Get(srv.URL + "/healthz")
	if err != nil || res.StatusCode != http.StatusOK {
		t.Fatalf("healthz: %v %v", res, err)
	}
	res.Body.Close() //nolint:errcheck,gosec // empty
}

// TestWriteQueries writes five queries of 8 values: cmd/load's readers must
// read them back, each vector of unit length.
func TestWriteQueries(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "q")
	if err := writeQueries(dir, 5, 8); err != nil {
		t.Fatal(err)
	}
	queries, err := beir.TestQueries(filepath.Join(dir, "data"))
	if err != nil || len(queries) != 5 {
		t.Fatalf("%d test queries, error %v: want 5", len(queries), err)
	}
	ids, vecs, dim, err := dense.ReadFaissFlat(filepath.Join(dir, "vectors"))
	if err != nil || dim != 8 || len(ids) != 5 {
		t.Fatalf("%d vectors of %d, error %v: want 5 of 8", len(ids), dim, err)
	}
	for i, id := range ids {
		if queries[id] == "" {
			t.Errorf("vector %s has no query", id)
		}
		var norm float64
		for _, x := range vecs[i*dim : (i+1)*dim] {
			norm += float64(x) * float64(x)
		}
		if math.Abs(norm-1) > 1e-6 {
			t.Errorf("vector %s: squared norm %g, want 1", id, norm)
		}
	}
}
