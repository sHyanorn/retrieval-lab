package qdrant

import (
	"context"
	"encoding/json"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/sparse"
)

func TestCollectionBody(t *testing.T) {
	for _, c := range []struct {
		col  Collection
		want string
	}{
		{Collection{Dim: 768, Code: Float32}, `{"hnsw_config":{"ef_construct":200,"m":16,"max_indexing_threads":8},"vectors":{"dense":{"distance":"Dot","on_disk":false,"size":768}}}`},
		{Collection{Dim: 4, Code: Int8, Sparse: true}, `{"hnsw_config":{"ef_construct":200,"m":16,"max_indexing_threads":8},"quantization_config":{"scalar":{"always_ram":true,"type":"int8"}},"sparse_vectors":{"bm25":{"index":{"on_disk":false}}},"vectors":{"dense":{"distance":"Dot","on_disk":false,"size":4}}}`},
		{Collection{Dim: 4, Code: Binary, IndexingThreshold: 1}, `{"hnsw_config":{"ef_construct":200,"m":16,"max_indexing_threads":8},"optimizers_config":{"indexing_threshold":1},"quantization_config":{"binary":{"always_ram":true}},"vectors":{"dense":{"distance":"Dot","on_disk":false,"size":4}}}`},
	} {
		got, err := c.col.Body(8)
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != c.want {
			t.Errorf("%+v:\n got %s\nwant %s", c.col, got, c.want)
		}
	}
	if _, err := (Collection{Dim: 4, Code: "pq"}).Body(8); err == nil {
		t.Error("an unknown code: no error")
	}
}

func TestSearchBody(t *testing.T) {
	v := []float32{0.5, -1}
	sp := sparse.Vector{Indices: []uint32{3, 9}, Values: []float32{1, 2}}
	for _, c := range []struct {
		s    Search
		want string
	}{
		{Search{Vector: v, K: 10, Mode: "dense", EF: 64, Code: Float32}, `{"limit":10,"params":{"hnsw_ef":64},"query":[0.5,-1],"using":"dense","with_payload":false}`},
		{Search{Vector: v, K: 10, Mode: "dense", EF: 64, Code: Int8}, `{"limit":10,"params":{"hnsw_ef":64,"quantization":{"oversampling":2,"rescore":true}},"query":[0.5,-1],"using":"dense","with_payload":false}`},
		{Search{Vector: v, K: 10, Mode: "dense", EF: 64, Code: Binary}, `{"limit":10,"params":{"hnsw_ef":64,"quantization":{"oversampling":3,"rescore":true}},"query":[0.5,-1],"using":"dense","with_payload":false}`},
		{Search{Vector: v, K: 10, Mode: "dense", Exact: true, Code: Binary}, `{"limit":10,"params":{"exact":true,"quantization":{"ignore":true}},"query":[0.5,-1],"using":"dense","with_payload":false}`},
		{Search{Sparse: sp, K: 5, Mode: "sparse"}, `{"limit":5,"query":{"indices":[3,9],"values":[1,2]},"using":"bm25","with_payload":false}`},
		{Search{K: 5, Mode: "sparse"}, `{"limit":5,"query":{"indices":[],"values":[]},"using":"bm25","with_payload":false}`},
		{Search{Vector: v, Sparse: sp, K: 10, Mode: "hybrid", BM25Depth: 1000, DenseDepth: 100, EF: 128, Code: Float32},
			`{"limit":10,"prefetch":[{"limit":1000,"query":{"indices":[3,9],"values":[1,2]},"using":"bm25"},{"limit":100,"params":{"hnsw_ef":128},"query":[0.5,-1],"using":"dense","with_payload":false}],"query":{"rrf":{"k":61}},"with_payload":false}`},
	} {
		got, err := c.s.Body()
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != c.want {
			t.Errorf("%+v:\n got %s\nwant %s", c.s, got, c.want)
		}
	}
	for _, s := range []Search{{Mode: "bm25"}, {Mode: "hybrid", BM25Depth: 100}} {
		if _, err := s.Body(); err == nil {
			t.Errorf("%+v: no error", s)
		}
	}
}

// Every float32 of an upsert reads back as the same float32.
func TestUpsertBodyKeepsFloat32(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 1))
	vec := make([]float32, 300)
	for i := range vec {
		vec[i] = float32(r.NormFloat64()) * float32(math.Pow(10, float64(r.IntN(20)-10)))
	}
	vec[0], vec[1] = math.SmallestNonzeroFloat32, math.MaxFloat32
	sp := sparse.Vector{Indices: []uint32{2, 4000000000}, Values: []float32{1.5, 0.1}}
	raw := UpsertBody([]Point{{Row: 7, Vector: vec, Sparse: &sp}, {Row: 8, Vector: vec[:2], Sparse: &sparse.Vector{}}})
	var body struct {
		Points []struct {
			ID     int `json:"id"`
			Vector struct {
				Dense []json.Number `json:"dense"`
				BM25  *struct {
					Indices []uint32      `json:"indices"`
					Values  []json.Number `json:"values"`
				} `json:"bm25"`
			} `json:"vector"`
		} `json:"points"`
	}
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	if err := dec.Decode(&body); err != nil {
		t.Fatalf("%v", err)
	}
	if len(body.Points) != 2 || body.Points[0].ID != 7 || body.Points[1].ID != 8 {
		t.Fatalf("points %+v", body.Points)
	}
	for i, n := range body.Points[0].Vector.Dense {
		f, err := strconv.ParseFloat(string(n), 32)
		if err != nil || float32(f) != vec[i] {
			t.Fatalf("value %d: %s, want %v", i, n, vec[i])
		}
	}
	if b := body.Points[0].Vector.BM25; b == nil || !reflect.DeepEqual(b.Indices, sp.Indices) || string(b.Values[1]) != "0.1" {
		t.Fatalf("sparse %+v", b)
	}
	if body.Points[1].Vector.BM25 != nil {
		t.Fatal("an empty sparse vector was sent")
	}
}

func TestDecodeAndPoints(t *testing.T) {
	hs, err := Decode([]byte(`{"result":{"points":[{"id":2,"version":3,"score":0.75},{"id":0,"score":-1}]},"status":"ok","time":0.1}`))
	if err != nil {
		t.Fatal(err)
	}
	got, err := Points{"a", "b", "c"}.Hits(hs)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []eval.Hit{{DocID: "c", Score: 0.75}, {DocID: "a", Score: -1}}) {
		t.Fatalf("%+v", got)
	}
	if _, err := (Points{"a"}).Hits([]Hit{{ID: 1}}); err == nil {
		t.Fatal("a point beyond the rows: no error")
	}
}

// Wait returns only once the collection is ready and, when asked, every
// point is in an HNSW segment by the telemetry.
func TestWait(t *testing.T) {
	var polls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := polls.Add(1)
		switch r.URL.Path {
		case "/collections/c":
			status := "yellow"
			if n > 2 {
				status = "green"
			}
			w.Write([]byte(`{"result":{"status":"` + status + `","optimizer_status":"ok","points_count":10,"indexed_vectors_count":10,"segments_count":2}}`)) //nolint:errcheck // test server
		case "/telemetry":
			plain := "plain"
			if n > 6 {
				plain = "hnsw"
			}
			w.Write([]byte(`{"result":{"collections":{"collections":[{"id":"other","shards":[]},{"id":"c","shards":[{"local":{"segments":[` + //nolint:errcheck // test server
				`{"info":{"num_points":6},"config":{"vector_data":{"dense":{"index":{"type":"hnsw"}}}}},` +
				`{"info":{"num_points":4},"config":{"vector_data":{"dense":{"index":{"type":"` + plain + `"}}}}}]}}]}]}}}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	c := Client{URL: srv.URL, HTTP: srv.Client()}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	in, ix, err := c.Wait(ctx, "c", 10, false, time.Millisecond)
	if err != nil || in.Status != "green" || ix["plain"] != 4 {
		t.Fatalf("without HNSW: %+v %v %v", in, ix, err)
	}
	in, ix, err = c.Wait(ctx, "c", 10, true, time.Millisecond)
	if err != nil || ix["hnsw"] != 10 {
		t.Fatalf("with HNSW: %+v %v %v", in, ix, err)
	}
	short, cancel2 := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel2()
	if _, _, err := c.Wait(short, "c", 11, false, time.Millisecond); err == nil {
		t.Fatal("a point count never reached: no error")
	}
}
