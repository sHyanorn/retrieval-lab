package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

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
