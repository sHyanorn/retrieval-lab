package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/qdrant"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/sparse"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

// A target is the server the requests go to: the path of its search, the
// request body of a query, and the hits a response's body holds. Both
// servers answer GET /healthz, which opens the pool.
type target struct {
	path   string
	body   func(id, text string, vec []float32) ([]byte, error)
	decode func(raw []byte) ([]eval.Hit, error)
}

// errDegraded is the error of a response of cmd/serve that answers a
// hybrid search from one branch (D067); its hits come with it.
var errDegraded = errors.New("degraded response")

// serveTarget is cmd/serve: POST /search with a serve.Request.
func serveTarget(k int, mode string) target {
	return target{
		path: "/search",
		body: func(_, text string, vec []float32) ([]byte, error) {
			return json.Marshal(serve.Request{Query: text, Vector: vec, K: k, Mode: mode})
		},
		decode: func(raw []byte) ([]eval.Hit, error) {
			var resp serve.Response
			if err := json.Unmarshal(raw, &resp); err != nil {
				return nil, err
			}
			if resp.Degraded != "" {
				return resp.EvalHits(), fmt.Errorf("%w: %s", errDegraded, resp.Degraded)
			}
			return resp.EvalHits(), nil
		},
	}
}

// qdrantOptions are the flags of -target qdrant.
type qdrantOptions struct {
	collection, build, sparse, code string
	ef, bm25Depth, denseDepth       int
}

// qdrantTarget is a Qdrant collection: POST
// /collections/COLLECTION/points/query with the body of internal/qdrant's
// Search, of mode dense, sparse or hybrid, for k hits; the point IDs of a
// response map to the build directory's document IDs. The sparse query
// vectors come from cmd/sparse's queries.jsonl in o.sparse.
func qdrantTarget(o qdrantOptions, k int, mode string) (target, error) {
	if o.collection == "" || o.build == "" {
		return target{}, fmt.Errorf("-target qdrant needs -collection and -build")
	}
	if mode != "dense" && mode != "sparse" && mode != "hybrid" {
		return target{}, fmt.Errorf("-target qdrant: -mode %s, want dense, sparse or hybrid", mode)
	}
	if mode != "sparse" && o.ef <= 0 {
		return target{}, fmt.Errorf("-target qdrant: a dense or hybrid search needs -ef")
	}
	ids, err := store.ReadIDs(o.build)
	if err != nil {
		return target{}, err
	}
	points := qdrant.Points(ids)
	var sparses map[string]sparse.Vector
	if mode != "dense" {
		if o.sparse == "" {
			return target{}, fmt.Errorf("-target qdrant: mode %s needs -sparse", mode)
		}
		f, err := os.Open(filepath.Join(o.sparse, "queries.jsonl"))
		if err != nil {
			return target{}, err
		}
		sparses, err = sparse.ReadQueries(f)
		f.Close() //nolint:errcheck // read-only
		if err != nil {
			return target{}, err
		}
	}
	return target{
		path: "/collections/" + o.collection + "/points/query",
		body: func(id, _ string, vec []float32) ([]byte, error) {
			s := qdrant.Search{Vector: vec, K: k, Mode: mode, BM25Depth: o.bm25Depth, DenseDepth: o.denseDepth, EF: o.ef, Code: qdrant.Code(o.code)}
			if mode != "dense" {
				v, ok := sparses[id]
				if !ok {
					return nil, fmt.Errorf("query %s has no sparse vector", id)
				}
				s.Sparse = v
			}
			if mode != "sparse" && vec == nil {
				return nil, fmt.Errorf("query %s has no vector", id)
			}
			return s.Body()
		},
		decode: func(raw []byte) ([]eval.Hit, error) {
			hs, err := qdrant.Decode(raw)
			if err != nil {
				return nil, err
			}
			return points.Hits(hs)
		},
	}, nil
}

// post sends body, a request encoded before the run, to the target under
// ctx and returns the hits and the status, 0 when none came; a status other
// than 200 is an error that holds the status and the body. The zero target
// is cmd/serve's, whose responses read the same whatever k and mode.
func (t target) post(ctx context.Context, c *http.Client, url string, body []byte) ([]eval.Hit, int, error) {
	if t.decode == nil {
		t = serveTarget(0, "")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url+t.path, bytes.NewReader(body))
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := c.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer res.Body.Close() //nolint:errcheck // read to the end below
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return nil, 0, err
	}
	if res.StatusCode != http.StatusOK {
		return nil, res.StatusCode, fmt.Errorf("status %d: %s", res.StatusCode, bytes.TrimSpace(raw))
	}
	hits, err := t.decode(raw)
	return hits, res.StatusCode, err
}

// writeRun sends every query, in ID order and one at a time, to the target
// at url and writes the hits in the order returned as a TREC run with
// eval.WriteRun's six decimals, the run that -expect reads.
func (t target) writeRun(w io.Writer, url string, queries map[string]string, vecs map[string][]float32, tag string) error {
	for _, id := range slices.Sorted(maps.Keys(queries)) {
		body, err := t.body(id, queries[id], vecs[id])
		if err != nil {
			return err
		}
		hits, _, err := t.post(context.Background(), http.DefaultClient, url, body)
		if err != nil {
			return fmt.Errorf("query %s: %w", id, err)
		}
		if err := eval.WriteRun(w, id, hits, tag); err != nil {
			return err
		}
	}
	return nil
}
