package serve

import (
	"bytes"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/vecindex/hnsw"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

const testDim = 8

var words = strings.Fields("apple banana cherry delta echo fig grape hotel india juliet kilo lima mike")

// vector is a random vector drawn from seed.
func vector(r *rand.Rand) []float32 {
	v := make([]float32, testDim)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	return v
}

// fakeEncoder gives each text a vector drawn from its hash.
func fakeEncoder(text string) ([]float32, error) {
	h := fnv.New64a()
	h.Write([]byte(text))
	return vector(rand.New(rand.NewPCG(h.Sum64(), 0))), nil
}

// testStore builds and opens a store of n documents of random words and
// vectors, and returns queries of random words.
func testStore(t *testing.T, n int, code dense.Code) (*store.Store, map[string]string) {
	t.Helper()
	r := rand.New(rand.NewPCG(3, 4))
	data, vectors := t.TempDir(), t.TempDir()
	var corpus bytes.Buffer
	var ids []string
	var vecs []float32
	for i := range n {
		id := fmt.Sprintf("d%03d", i)
		var text []string
		for range 2 + r.IntN(6) {
			text = append(text, words[r.IntN(len(words))])
		}
		line, err := json.Marshal(beir.Doc{ID: id, Text: strings.Join(text, " ")})
		if err != nil {
			t.Fatal(err)
		}
		corpus.Write(append(line, '\n'))
		ids = append(ids, id)
		vecs = append(vecs, vector(r)...)
	}
	if err := os.WriteFile(filepath.Join(data, "corpus.jsonl"), corpus.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := dense.WriteFaissFlat(vectors, ids, vecs, testDim); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "build")
	if _, err := store.Build(data, vectors, out, "test/model", []uint64{1}, hnsw.Config{M: 4, EfConstruction: 20, Workers: 1}); err != nil {
		t.Fatal(err)
	}
	st, err := store.Open(out, "test/model", testDim, 1, code)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() }) //nolint:errcheck // test cleanup
	queries := map[string]string{}
	for i := range 30 {
		queries[fmt.Sprintf("q%02d", i)] = words[r.IntN(len(words))] + " " + words[r.IntN(len(words))]
	}
	return st, queries
}

// TestHTTPEqualsInProcess sends every query over HTTP in each mode, from
// the text and with the vector, with each code, and requires the hits, scores to the bit,
// and the run file to equal those of the in-process searcher.
func TestHTTPEqualsInProcess(t *testing.T) {
	for _, code := range []dense.Code{dense.Float32, dense.Int8, dense.Binary} {
		t.Run(string(code), func(t *testing.T) { httpEqualsInProcess(t, code) })
	}
}

func httpEqualsInProcess(t *testing.T, code dense.Code) {
	st, queries := testStore(t, 120, code)
	s, err := NewSearcher(st, fakeEncoder, Config{EF: 40, DenseDepth: 20, BM25Depth: 30, Code: code}, 4)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(Handler(s))
	defer srv.Close()
	c := Client{URL: srv.URL, HTTP: srv.Client()}
	withVectors := map[string][]float32{}
	for qid, q := range queries {
		withVectors[qid], _ = fakeEncoder(q) //nolint:errcheck // it does not fail
	}
	for _, mode := range []string{"hybrid", "dense", "bm25"} {
		for name, vecs := range map[string]map[string][]float32{"text": nil, "vector": withVectors} {
			var local, remote bytes.Buffer
			inProcess := func(r Request) ([]eval.Hit, error) {
				hits, _, err := s.Search(r)
				return hits, err
			}
			overHTTP := func(r Request) ([]eval.Hit, error) {
				resp, err := c.Search(r)
				if err != nil {
					return nil, err
				}
				want, _, err := s.Search(r)
				if err != nil {
					return nil, err
				}
				if got := resp.EvalHits(); !slices.Equal(got, want) {
					t.Errorf("%s from %s, %q: %v over HTTP, %v in process", mode, name, r.Query, got, want)
				}
				return resp.EvalHits(), nil
			}
			if err := WriteRun(&local, queries, vecs, mode, 25, "t", inProcess); err != nil {
				t.Fatal(err)
			}
			if err := WriteRun(&remote, queries, vecs, mode, 25, "t", overHTTP); err != nil {
				t.Fatal(err)
			}
			if local.Len() == 0 || !bytes.Equal(local.Bytes(), remote.Bytes()) {
				t.Errorf("%s from %s: the run over HTTP differs from the run in process", mode, name)
			}
		}
	}
}

// TestModes checks each mode against the functions it is made of.
func TestModes(t *testing.T) {
	for _, code := range []dense.Code{dense.Float32, dense.Int8, dense.Binary} {
		t.Run(string(code), func(t *testing.T) { modes(t, code) })
	}
}

func modes(t *testing.T, code dense.Code) {
	st, queries := testStore(t, 120, code)
	cfg := Config{EF: 40, DenseDepth: 20, BM25Depth: 30, Code: code}
	graph := func(v []float32, k int) []eval.Hit {
		if code == dense.Float32 {
			return st.Dense.SearchGraph(st.Graph, v, k, cfg.EF, "")
		}
		return st.Dense.SearchCoded(st.Graph, st.Codes, code, v, k, cfg.EF, "")
	}
	s, err := NewSearcher(st, fakeEncoder, cfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range queries {
		v, _ := fakeEncoder(q) //nolint:errcheck // it does not fail
		bm, err := st.BM25.Search(q, 10)
		if err != nil {
			t.Fatal(err)
		}
		if got, _, err := s.Search(Request{Query: q, K: 10, Mode: "bm25"}); err != nil || !slices.Equal(got, bm) {
			t.Errorf("bm25 %q: %v, want %v (%v)", q, got, bm, err)
		}
		dn := graph(v, 10)
		if got, stages, err := s.Search(Request{Query: q, K: 10, Mode: "dense"}); err != nil || !slices.Equal(got, dn) || stages.Encode == 0 {
			t.Errorf("dense %q: %v, want %v (%v, %+v)", q, got, dn, err, stages)
		}
		if _, stages, err := s.Search(Request{Vector: v, K: 10, Mode: "dense"}); err != nil || stages.Encode != 0 {
			t.Errorf("dense %q with its vector: encoded (%v)", q, err)
		}
		bmDeep, err := st.BM25.Search(q, cfg.BM25Depth)
		if err != nil {
			t.Fatal(err)
		}
		dnDeep := graph(v, cfg.DenseDepth)
		var want []eval.Hit
		scores := map[string]float64{}
		for _, run := range [][]eval.Hit{bmDeep, dnDeep} {
			for rank, h := range run {
				scores[h.DocID] += 1 / float64(60+rank+1)
			}
		}
		for id, sc := range scores {
			want = append(want, eval.Hit{DocID: id, Score: sc})
		}
		slices.SortFunc(want, func(a, b eval.Hit) int {
			if a.Score != b.Score {
				if a.Score > b.Score {
					return -1
				}
				return 1
			}
			return strings.Compare(a.DocID, b.DocID)
		})
		if got, _, err := s.Search(Request{Query: q, K: 10, Mode: "hybrid"}); err != nil || !slices.Equal(got, want[:10]) {
			t.Errorf("hybrid %q: %v, want %v (%v)", q, got, want[:10], err)
		}
	}
}

// TestRejects sends requests that are wrong, and one beyond the waiting
// limit while the only slot is held.
func TestRejects(t *testing.T) {
	st, _ := testStore(t, 40, dense.Float32)
	if _, err := NewSearcher(st, fakeEncoder, Config{EF: 20, DenseDepth: 10, BM25Depth: 10, Code: dense.Int8}, 1); err == nil {
		t.Error("a searcher with int8 on a float32 store")
	}
	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	blocking := func(q string) ([]float32, error) {
		entered <- struct{}{}
		<-release
		return fakeEncoder(q)
	}
	s, err := NewSearcher(st, blocking, Config{EF: 20, DenseDepth: 10, BM25Depth: 10, Code: dense.Float32}, 1)
	if err != nil {
		t.Fatal(err)
	}
	s.wait = 0
	srv := httptest.NewServer(Handler(s))
	defer srv.Close()
	post := func(body string) int {
		res, err := srv.Client().Post(srv.URL+"/search", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close() //nolint:errcheck // only the status matters
		return res.StatusCode
	}
	vec, _ := json.Marshal(make([]float32, testDim)) //nolint:errcheck // a slice of floats marshals
	for body, want := range map[string]int{
		`{"query": "apple", "k": 0, "mode": "bm25"}`:                     http.StatusBadRequest,
		`{"query": "apple", "k": 1001, "mode": "bm25"}`:                  http.StatusBadRequest,
		`{"query": "apple", "k": 10, "mode": "exact"}`:                   http.StatusBadRequest,
		`{"k": 10, "mode": "hybrid", "vector": ` + string(vec) + `}`:     http.StatusBadRequest,
		`{"query": "apple", "k": 10, "mode": "dense", "vector": [1, 2]}`: http.StatusBadRequest,
		`{"query": "apple", "k": 10`:                                     http.StatusBadRequest,
		`{"k": 10, "mode": "dense", "vector": ` + string(vec) + `}`:      http.StatusOK,
		`{"query": "apple banana", "k": 10, "mode": "bm25"}`:             http.StatusOK,
	} {
		if got := post(body); got != want {
			t.Errorf("%s: status %d, want %d", body, got, want)
		}
	}
	done := make(chan int)
	go func() { done <- post(`{"query": "apple", "k": 10, "mode": "dense"}`) }()
	<-entered // the first request holds the slot in the encoder
	if got := post(`{"query": "banana", "k": 10, "mode": "bm25"}`); got != http.StatusServiceUnavailable {
		t.Errorf("a request beyond the limit: status %d, want 503", got)
	}
	close(release)
	if got := <-done; got != http.StatusOK {
		t.Errorf("the request that held the slot: status %d", got)
	}
	if res, err := srv.Client().Get(srv.URL + "/healthz"); err != nil || res.StatusCode != http.StatusOK {
		t.Errorf("healthz: %v, %v", res, err)
	}
}
