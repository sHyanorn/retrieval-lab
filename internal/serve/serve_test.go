package serve

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"log"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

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
				hits, _, err := s.Search(context.Background(), r)
				return hits, err
			}
			overHTTP := func(r Request) ([]eval.Hit, error) {
				resp, err := c.Search(r)
				if err != nil {
					return nil, err
				}
				want, _, err := s.Search(context.Background(), r)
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
		if got, _, err := s.Search(context.Background(), Request{Query: q, K: 10, Mode: "bm25"}); err != nil || !slices.Equal(got, bm) {
			t.Errorf("bm25 %q: %v, want %v (%v)", q, got, bm, err)
		}
		dn := graph(v, 10)
		if got, stages, err := s.Search(context.Background(), Request{Query: q, K: 10, Mode: "dense"}); err != nil || !slices.Equal(got, dn) || stages.Encode == 0 {
			t.Errorf("dense %q: %v, want %v (%v, %+v)", q, got, dn, err, stages)
		}
		if _, stages, err := s.Search(context.Background(), Request{Vector: v, K: 10, Mode: "dense"}); err != nil || stages.Encode != 0 {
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
		if got, _, err := s.Search(context.Background(), Request{Query: q, K: 10, Mode: "hybrid"}); err != nil || !slices.Equal(got, want[:10]) {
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

// post sends body to srv's POST /search under ctx and returns the status
// and the body of the response.
func post(ctx context.Context, srv *httptest.Server, body string) (int, []byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/search", strings.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	res, err := srv.Client().Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer res.Body.Close() //nolint:errcheck // read to the end below
	raw, err := io.ReadAll(res.Body)
	return res.StatusCode, raw, err
}

// waitHeld waits up to 5 s until s holds n requests and reports whether it
// does.
func waitHeld(s *Searcher, n int64) bool {
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(time.Millisecond) {
		if s.held.Load() == n {
			return true
		}
	}
	return false
}

// TestHybridWithAFailedEncoder serves a hybrid request whose encoder fails:
// the response holds BM25's hits fused as a single list, names the dense
// branch and its error, and the server logs it.
func TestHybridWithAFailedEncoder(t *testing.T) {
	st, _ := testStore(t, 120, dense.Float32)
	cfg := Config{EF: 40, DenseDepth: 20, BM25Depth: 30, Code: dense.Float32}
	failing := func(string) ([]float32, error) { return nil, errors.New("onnx: session closed") }
	s, err := NewSearcher(st, failing, cfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	var logged bytes.Buffer
	log.SetOutput(&logged)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	srv := httptest.NewServer(Handler(s))
	defer srv.Close()
	status, raw, err := post(context.Background(), srv, `{"query": "apple banana", "k": 10, "mode": "hybrid"}`)
	if err != nil {
		t.Fatal(err)
	}
	if status != http.StatusOK {
		t.Fatalf("status %d (%s), want 200 with BM25's hits", status, bytes.TrimSpace(raw))
	}
	var resp struct {
		Hits     []Hit  `json:"hits"`
		Degraded string `json:"degraded"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatal(err)
	}
	lexical, err := st.BM25.Search("apple banana", cfg.BM25Depth)
	if err != nil {
		t.Fatal(err)
	}
	var want []Hit
	for _, h := range Fuse(lexical, nil, cfg, 10) {
		want = append(want, Hit{h.DocID, h.Score})
	}
	if len(want) == 0 || !slices.Equal(resp.Hits, want) {
		t.Errorf("hits %v, want BM25's fused alone, %v", resp.Hits, want)
	}
	if resp.Degraded != "dense: onnx: session closed" {
		t.Errorf("degraded %q, want the dense branch and its error", resp.Degraded)
	}
	if !strings.Contains(logged.String(), "dense: onnx: session closed") {
		t.Errorf("the server logged %q, without the failed branch", logged.String())
	}
	// In process, the hits come with the branch's error, so that cmd/serve
	// -run and -times stop.
	hits, _, err := s.Search(context.Background(), Request{Query: "apple banana", K: 10, Mode: "hybrid"})
	var branch *BranchError
	if !errors.As(err, &branch) || branch.Branch != "dense" || len(hits) != len(want) {
		t.Errorf("in process: %d hits, %v; want %d and the dense branch's error", len(hits), err, len(want))
	}
}

// TestHybridWithASlowEncoder serves a hybrid request whose encoder returns
// long after the deadline: the response comes within the deadline of BM25's
// hits, holds them fused as a single list, names the dense branch, and
// reports no time for the stages of the branch it dropped.
func TestHybridWithASlowEncoder(t *testing.T) {
	st, _ := testStore(t, 120, dense.Float32)
	const deadline, margin, stall = 50 * time.Millisecond, 400 * time.Millisecond, time.Second
	cfg := Config{EF: 40, DenseDepth: 20, BM25Depth: 30, Code: dense.Float32, Deadline: deadline}
	returned := make(chan struct{}, 1)
	slow := func(q string) ([]float32, error) {
		defer func() { returned <- struct{}{} }()
		time.Sleep(stall)
		return fakeEncoder(q)
	}
	s, err := NewSearcher(st, slow, cfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	log.SetOutput(io.Discard)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	srv := httptest.NewServer(Handler(s))
	defer srv.Close()
	start := time.Now()
	status, raw, err := post(context.Background(), srv, `{"query": "apple banana", "k": 10, "mode": "hybrid"}`)
	took := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	var resp struct {
		Hits     []Hit              `json:"hits"`
		Stages   map[string]float64 `json:"stages_us"`
		Degraded string             `json:"degraded"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatalf("status %d, %s: %v", status, bytes.TrimSpace(raw), err)
	}
	if status != http.StatusOK || took > deadline+margin || !strings.HasPrefix(resp.Degraded, "dense: ") {
		t.Errorf("status %d in %v, degraded %q; want 200 within %v, naming the dense branch", status, took.Round(time.Millisecond), resp.Degraded, deadline+margin)
	}
	lexical, err := st.BM25.Search("apple banana", cfg.BM25Depth)
	if err != nil {
		t.Fatal(err)
	}
	var want []Hit
	for _, h := range Fuse(lexical, nil, cfg, 10) {
		want = append(want, Hit{h.DocID, h.Score})
	}
	if len(want) == 0 || !slices.Equal(resp.Hits, want) {
		t.Errorf("hits %v, want BM25's fused alone, %v", resp.Hits, want)
	}
	if resp.Stages["encode"] != 0 || resp.Stages["dense"] != 0 || resp.Stages["bm25"] == 0 {
		t.Errorf("stages_us %v: want BM25's time and none for the dropped branch", resp.Stages)
	}
	<-returned // the encoder returns before the store closes
}

// TestReadTimes reads a record written before the wait was recorded and
// one written after.
func TestReadTimes(t *testing.T) {
	recs, err := ReadTimes(strings.NewReader(`{"config":"c","seed":1,"pass":0,"query":"q1","total_ns":9,"encode_ns":1,"bm25_ns":2,"dense_ns":3,"fuse_ns":4}
{"config":"c","seed":1,"pass":0,"query":"q2","total_ns":9,"encode_ns":1,"bm25_ns":2,"dense_ns":3,"fuse_ns":4,"wait_ns":5}
`))
	want := []TimeRecord{{"c", 1, 0, "q1", 9, 1, 2, 3, 4, 0}, {"c", 1, 0, "q2", 9, 1, 2, 3, 4, 5}}
	if err != nil || !slices.Equal(recs, want) {
		t.Errorf("%+v, %v; want %+v", recs, err, want)
	}
}

// TestGoneClientLeavesTheQueue fills a searcher of one slot and one waiting
// place, cancels the waiting request and sends another: it takes the place
// the cancelled request left, and the cancelled request's search never runs.
func TestGoneClientLeavesTheQueue(t *testing.T) {
	st, _ := testStore(t, 40, dense.Float32)
	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	var mu sync.Mutex
	encoded := map[string]int{}
	blocking := func(q string) ([]float32, error) {
		mu.Lock()
		encoded[q]++
		mu.Unlock()
		if q == "apple" {
			entered <- struct{}{}
			<-release
		}
		return fakeEncoder(q)
	}
	s, err := NewSearcher(st, blocking, Config{EF: 20, DenseDepth: 10, BM25Depth: 10, Code: dense.Float32}, 1)
	if err != nil {
		t.Fatal(err)
	}
	s.wait = 1
	srv := httptest.NewServer(Handler(s))
	defer srv.Close()
	send := func(body string) chan int {
		status := make(chan int, 1)
		go func() {
			s, _, err := post(context.Background(), srv, body)
			if err != nil {
				t.Error(err)
			}
			status <- s
		}()
		return status
	}
	first := send(`{"query": "apple", "k": 10, "mode": "dense"}`)
	<-entered // the first request holds the slot in the encoder
	ctx, cancel := context.WithCancel(context.Background())
	gone := make(chan error)
	go func() {
		_, _, err := post(ctx, srv, `{"query": "banana", "k": 10, "mode": "dense"}`)
		gone <- err
	}()
	if !waitHeld(s, 2) {
		t.Fatal("the second request never reached the queue")
	}
	cancel()
	if err := <-gone; !errors.Is(err, context.Canceled) {
		t.Fatalf("the cancelled request: %v", err)
	}
	left := waitHeld(s, 1)
	third := send(`{"query": "cherry", "k": 10, "mode": "bm25"}`)
	if left {
		waitHeld(s, 2) // the third request waits for the slot
	} else {
		// The cancelled request kept its place, so the third is answered
		// while the slot is still held.
		t.Errorf("a request sent after the cancelled one: status %d, want 200 once the slot is free", <-third)
		third <- http.StatusOK
	}
	close(release)
	if status := <-first; status != http.StatusOK {
		t.Errorf("the request that held the slot: status %d", status)
	}
	if status := <-third; status != http.StatusOK {
		t.Errorf("the request sent after the cancelled one: status %d", status)
	}
	waitHeld(s, 0)
	mu.Lock()
	defer mu.Unlock()
	if n := encoded["banana"]; n != 0 {
		t.Errorf("the cancelled request's search ran: its query encoded %d times", n)
	}
}

// TestStagesIncludeTheWait holds a searcher's only slot for 50 ms while a
// BM25 request waits for it, and requires the response's stages to report
// that wait.
func TestStagesIncludeTheWait(t *testing.T) {
	st, _ := testStore(t, 40, dense.Float32)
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
	srv := httptest.NewServer(Handler(s))
	defer srv.Close()
	first := make(chan int)
	go func() {
		status, _, err := post(context.Background(), srv, `{"query": "apple", "k": 10, "mode": "dense"}`)
		if err != nil {
			t.Error(err)
		}
		first <- status
	}()
	<-entered // the first request holds the slot in the encoder
	type answer struct {
		status int
		raw    []byte
		err    error
	}
	second := make(chan answer)
	go func() {
		status, raw, err := post(context.Background(), srv, `{"query": "banana", "k": 10, "mode": "bm25"}`)
		second <- answer{status, raw, err}
	}()
	if !waitHeld(s, 2) {
		t.Fatal("the second request never reached the queue")
	}
	const held = 50 * time.Millisecond
	time.Sleep(held)
	close(release)
	if status := <-first; status != http.StatusOK {
		t.Errorf("the request that held the slot: status %d", status)
	}
	a := <-second
	if a.err != nil || a.status != http.StatusOK {
		t.Fatalf("the waiting request: status %d, %v", a.status, a.err)
	}
	var resp struct {
		Hits   []Hit              `json:"hits"`
		Stages map[string]float64 `json:"stages_us"`
	}
	var fields map[string]json.RawMessage
	if err := errors.Join(json.Unmarshal(a.raw, &resp), json.Unmarshal(a.raw, &fields)); err != nil {
		t.Fatal(err)
	}
	if len(fields) != 2 || len(resp.Hits) == 0 {
		t.Errorf("response %s: want its hits and stages alone", a.raw)
	}
	if w, ok := resp.Stages["wait"]; !ok || w < float64(held.Microseconds()) {
		t.Errorf("stages_us %v: want a wait of at least %d µs, the time the request waited for its slot", resp.Stages, held.Microseconds())
	}
}
