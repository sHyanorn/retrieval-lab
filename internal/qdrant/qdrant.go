// Package qdrant is the client of the Qdrant comparator (D027, D060): it
// creates a collection with this system's graph settings, uploads the
// document vectors of a build directory and BM25 flat's sparse vectors, waits
// until the collection is indexed, and encodes and decodes searches over
// REST. A point's ID is its row in the build directory's vectors, which
// Points maps back to the document ID.
package qdrant

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/sparse"
)

// The names of the two vectors of a point.
const (
	Dense  = "dense"
	Sparse = "bm25"
)

// Code is the representation the HNSW search scores candidates in.
type Code string

const (
	Float32 Code = "float32"
	Int8    Code = "int8"   // scalar quantization at its default quantile
	Binary  Code = "binary" // binary quantization
)

// Oversampling is the oversampling of D027's rescoring for each quantized
// code.
var Oversampling = map[Code]float64{Int8: 2, Binary: 3}

// Collection is a collection's settings.
type Collection struct {
	Dim    int
	Code   Code
	Sparse bool // a sparse vector of BM25 flat beside the dense one
	// IndexingThreshold, in KB, replaces Qdrant's default when above 0: for
	// tests on collections too small to get an HNSW index otherwise.
	IndexingThreshold int
}

// Body returns the request body that creates c: M 16 and ef_construct 200
// (D027), indexing on threads indexing threads, the dense vectors and any
// quantized copy in memory, and every other setting at Qdrant's default.
func (c Collection) Body(threads int) ([]byte, error) {
	hnsw := map[string]any{"m": 16, "ef_construct": 200, "max_indexing_threads": threads}
	body := map[string]any{
		"vectors":     map[string]any{Dense: map[string]any{"size": c.Dim, "distance": "Dot", "on_disk": false}},
		"hnsw_config": hnsw,
	}
	if c.IndexingThreshold > 0 {
		body["optimizers_config"] = map[string]any{"indexing_threshold": c.IndexingThreshold}
	}
	if c.Sparse {
		body["sparse_vectors"] = map[string]any{Sparse: map[string]any{"index": map[string]any{"on_disk": false}}}
	}
	switch c.Code {
	case Float32:
	case Int8:
		body["quantization_config"] = map[string]any{"scalar": map[string]any{"type": "int8", "always_ram": true}}
	case Binary:
		body["quantization_config"] = map[string]any{"binary": map[string]any{"always_ram": true}}
	default:
		return nil, fmt.Errorf("code %q: want float32, int8 or binary", c.Code)
	}
	return json.Marshal(body)
}

// Client talks to one Qdrant server.
type Client struct {
	URL  string // the server's base URL
	HTTP *http.Client
}

// Do sends a request with body (nil for none) and decodes the "result" of
// the response into out, if out is not nil. A status other than 200 is an
// error that holds the status and the body.
func (c Client) Do(ctx context.Context, method, path string, body []byte, out any) error {
	var rd io.Reader
	if body != nil {
		rd = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.URL+path, rd)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	res, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close() //nolint:errcheck // read to the end below
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return err
	}
	if res.StatusCode != http.StatusOK {
		return fmt.Errorf("%s %s: status %d: %s", method, path, res.StatusCode, bytes.TrimSpace(raw))
	}
	if out == nil {
		return nil
	}
	var env struct {
		Result json.RawMessage `json:"result"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		return fmt.Errorf("%s %s: %w", method, path, err)
	}
	return json.Unmarshal(env.Result, out)
}

// Create creates collection name with c's settings; an existing collection
// of that name is deleted first.
func (c Client) Create(ctx context.Context, name string, col Collection, threads int) error {
	if err := c.Do(ctx, http.MethodDelete, "/collections/"+name, nil, nil); err != nil {
		return err
	}
	body, err := col.Body(threads)
	if err != nil {
		return err
	}
	return c.Do(ctx, http.MethodPut, "/collections/"+name, body, nil)
}

// Info is the part of a collection's description the upload waits on.
// IndexedVectors counts the sparse vectors too, so whether the dense vectors
// are in an HNSW index is read per segment (DenseIndex).
type Info struct {
	Status          string          `json:"status"`
	OptimizerStatus json.RawMessage `json:"optimizer_status"`
	Points          int64           `json:"points_count"`
	IndexedVectors  int64           `json:"indexed_vectors_count"`
	Segments        int64           `json:"segments_count"`
	Config          json.RawMessage `json:"config"`
}

// Info returns collection name's description.
func (c Client) Info(ctx context.Context, name string) (Info, error) {
	var in Info
	err := c.Do(ctx, http.MethodGet, "/collections/"+name, nil, &in)
	return in, err
}

// Ready reports whether in holds points points and Qdrant has finished
// with it: green and its optimizer ok.
func (in Info) Ready(points int64) bool {
	return in.Status == "green" && string(in.OptimizerStatus) == `"ok"` && in.Points == points
}

// Index counts the points of a collection's segments by the index of their
// dense vectors: "hnsw", "plain" (searched exhaustively: a segment below
// Qdrant's indexing threshold) and any other type Qdrant names.
type Index map[string]int64

// DenseIndex reads collection name's segments from Qdrant's own telemetry
// endpoint, which only answers the caller.
func (c Client) DenseIndex(ctx context.Context, name string) (Index, error) {
	var t struct {
		Collections struct {
			Collections []struct {
				ID     string `json:"id"`
				Shards []struct {
					Local *struct {
						Segments []struct {
							Info struct {
								Points int64 `json:"num_points"`
							} `json:"info"`
							Config struct {
								Vectors map[string]struct {
									Index struct {
										Type string `json:"type"`
									} `json:"index"`
								} `json:"vector_data"`
							} `json:"config"`
						} `json:"segments"`
					} `json:"local"`
				} `json:"shards"`
			} `json:"collections"`
		} `json:"collections"`
	}
	if err := c.Do(ctx, http.MethodGet, "/telemetry?details_level=10", nil, &t); err != nil {
		return nil, err
	}
	for _, col := range t.Collections.Collections {
		if col.ID != name {
			continue
		}
		ix := Index{}
		for _, sh := range col.Shards {
			if sh.Local == nil {
				continue
			}
			for _, seg := range sh.Local.Segments {
				ix[seg.Config.Vectors[Dense].Index.Type] += seg.Info.Points
			}
		}
		return ix, nil
	}
	return nil, fmt.Errorf("telemetry has no collection %s", name)
}

// Wait polls collection name every interval until it is Ready for points
// and, with hnsw, every point's dense vector is in an HNSW index; it returns
// the collection's description then.
func (c Client) Wait(ctx context.Context, name string, points int64, hnsw bool, interval time.Duration) (Info, Index, error) {
	for {
		in, err := c.Info(ctx, name)
		if err != nil {
			return in, nil, err
		}
		var ix Index
		if in.Ready(points) {
			if ix, err = c.DenseIndex(ctx, name); err != nil {
				return in, ix, err
			}
			if !hnsw || ix["hnsw"] == points {
				return in, ix, nil
			}
		}
		select {
		case <-ctx.Done():
			return in, ix, fmt.Errorf("collection %s not ready (%s, %d of %d points, dense index %v): %w", name, in.Status, in.Points, points, ix, ctx.Err())
		case <-time.After(interval):
		}
	}
}

// Point is a point of an upload.
type Point struct {
	Row    int
	Vector []float32
	Sparse *sparse.Vector // nil or empty: none
}

// UpsertBody returns the body of an upsert of pts. Each value is written as
// the shortest decimal that reads back as the same float32.
func UpsertBody(pts []Point) []byte {
	var b bytes.Buffer
	b.WriteString(`{"points":[`)
	for i, p := range pts {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(`{"id":`)
		b.WriteString(strconv.Itoa(p.Row))
		b.WriteString(`,"vector":{"` + Dense + `":`)
		writeFloats(&b, p.Vector)
		if p.Sparse != nil && len(p.Sparse.Indices) > 0 {
			b.WriteString(`,"` + Sparse + `":`)
			writeSparse(&b, *p.Sparse)
		}
		b.WriteString(`}}`)
	}
	b.WriteString(`]}`)
	return b.Bytes()
}

func writeFloats(b *bytes.Buffer, v []float32) {
	b.WriteByte('[')
	for i, x := range v {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.FormatFloat(float64(x), 'g', -1, 32))
	}
	b.WriteByte(']')
}

func writeSparse(b *bytes.Buffer, v sparse.Vector) {
	b.WriteString(`{"indices":[`)
	for i, x := range v.Indices {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.FormatUint(uint64(x), 10))
	}
	b.WriteString(`],"values":`)
	writeFloats(b, v.Values)
	b.WriteByte('}')
}

// Upsert uploads pts into collection name and returns once Qdrant has
// applied them.
func (c Client) Upsert(ctx context.Context, name string, pts []Point) error {
	return c.Do(ctx, http.MethodPut, "/collections/"+name+"/points?wait=true", UpsertBody(pts), nil)
}

// Search is one query.
type Search struct {
	Vector []float32     // the dense query vector; nil in a sparse search
	Sparse sparse.Vector // the sparse query vector, in a sparse or hybrid search
	K      int           // hits returned
	// Mode is "dense", "sparse" or "hybrid": RRF with k 61 over a sparse
	// prefetch of BM25Depth hits and a dense one of DenseDepth (D027).
	Mode                  string
	BM25Depth, DenseDepth int
	EF                    int  // hnsw_ef of the dense search
	Exact                 bool // the dense search scores every vector in float32
	Code                  Code // the collection's code, for the rescoring of D027
}

// RRFK is the RRF constant that, on Qdrant's ranks counted from 0, gives
// D015's 1 / (60 + rank) (lib/segment/src/common/reciprocal_rank_fusion.rs
// at v1.20.3: 1 / (position + k)).
const RRFK = 61

// Body returns the request body of s for POST
// /collections/{name}/points/query.
func (s Search) Body() ([]byte, error) {
	if s.Sparse.Indices == nil {
		s.Sparse = sparse.Vector{Indices: []uint32{}, Values: []float32{}}
	}
	switch s.Mode {
	case "dense":
		return json.Marshal(s.dense(s.K))
	case "sparse":
		return json.Marshal(map[string]any{"query": s.Sparse, "using": Sparse, "limit": s.K, "with_payload": false})
	case "hybrid":
		if s.BM25Depth <= 0 || s.DenseDepth <= 0 {
			return nil, fmt.Errorf("hybrid search with depths %d and %d", s.BM25Depth, s.DenseDepth)
		}
		pre := []any{
			map[string]any{"query": s.Sparse, "using": Sparse, "limit": s.BM25Depth},
			s.dense(s.DenseDepth),
		}
		return json.Marshal(map[string]any{"prefetch": pre, "query": map[string]any{"rrf": map[string]any{"k": RRFK}}, "limit": s.K, "with_payload": false})
	}
	return nil, fmt.Errorf("mode %q: want dense, sparse or hybrid", s.Mode)
}

func (s Search) dense(limit int) map[string]any {
	params := map[string]any{}
	if s.Exact {
		params["exact"] = true
		params["quantization"] = map[string]any{"ignore": true}
	} else {
		params["hnsw_ef"] = s.EF
		if o, ok := Oversampling[s.Code]; ok {
			params["quantization"] = map[string]any{"rescore": true, "oversampling": o}
		}
	}
	return map[string]any{"query": s.Vector, "using": Dense, "limit": limit, "params": params, "with_payload": false}
}

// Hit is a point of a search's response.
type Hit struct {
	ID    int64   `json:"id"`
	Score float32 `json:"score"`
}

// Decode reads the response of a search, a whole response body.
func Decode(raw []byte) ([]Hit, error) {
	var env struct {
		Result struct {
			Points []Hit `json:"points"`
		} `json:"result"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		return nil, err
	}
	return env.Result.Points, nil
}

// Points maps point IDs to document IDs.
type Points []string

// Hits returns hs as eval hits, scores as Qdrant gives them.
func (p Points) Hits(hs []Hit) ([]eval.Hit, error) {
	out := make([]eval.Hit, len(hs))
	for i, h := range hs {
		if h.ID < 0 || h.ID >= int64(len(p)) {
			return nil, fmt.Errorf("point %d: no such row", h.ID)
		}
		out[i] = eval.Hit{DocID: p[h.ID], Score: float64(h.Score)}
	}
	return out, nil
}

// Query sends s to collection name and returns its hits.
func (c Client) Query(ctx context.Context, name string, s Search) ([]Hit, error) {
	body, err := s.Body()
	if err != nil {
		return nil, err
	}
	var out struct {
		Points []Hit `json:"points"`
	}
	if err := c.Do(ctx, http.MethodPost, "/collections/"+name+"/points/query", body, &out); err != nil {
		return nil, err
	}
	return out.Points, nil
}
