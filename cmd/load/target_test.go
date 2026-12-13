package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// qdrantFixture writes a build directory of three points and cmd/sparse's
// queries.jsonl for queries q1 and q2.
func qdrantFixture(t *testing.T) (build, sparseDir string) {
	t.Helper()
	dir := t.TempDir()
	build = filepath.Join(dir, "build")
	sparseDir = filepath.Join(dir, "sparse")
	for _, d := range []string{build, sparseDir} {
		if err := os.Mkdir(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(build, "docid"), []byte("d0\nd1\nd2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	q := `{"id":"q1","indices":[3,7],"values":[1,2]}` + "\n" + `{"id":"q2","indices":[1],"values":[1]}` + "\n"
	if err := os.WriteFile(filepath.Join(sparseDir, "queries.jsonl"), []byte(q), 0o644); err != nil {
		t.Fatal(err)
	}
	return build, sparseDir
}

// fakeQdrant answers /healthz and a collection's queries with points 2 and
// 0, and records each query's body.
func fakeQdrant(t *testing.T, bodies chan<- map[string]any) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/healthz":
			io.WriteString(w, "healthz check passed") //nolint:errcheck // the client fails the test
		case "/collections/c/points/query":
			var b map[string]any
			if err := json.NewDecoder(req.Body).Decode(&b); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			select {
			case bodies <- b:
			default:
			}
			io.WriteString(w, `{"result":{"points":[{"id":2,"version":0,"score":0.75},{"id":0,"version":0,"score":0.5}]},"status":"ok","time":0.0001}`) //nolint:errcheck // the client fails the test
		default:
			http.NotFound(w, req)
		}
	}))
}

func TestQdrantTarget(t *testing.T) {
	build, sparseDir := qdrantFixture(t)
	bodies := make(chan map[string]any, 1)
	srv := fakeQdrant(t, bodies)
	defer srv.Close()
	tg, err := qdrantTarget(qdrantOptions{collection: "c", build: build, sparse: sparseDir, code: "int8", ef: 50, bm25Depth: 1000, denseDepth: 100}, 10, "hybrid")
	if err != nil {
		t.Fatal(err)
	}
	body, err := tg.body("q1", "text", []float32{0.5, 0.25})
	if err != nil {
		t.Fatal(err)
	}
	hits, status, err := tg.post(t.Context(), http.DefaultClient, srv.URL, body)
	if err != nil || status != http.StatusOK {
		t.Fatalf("post: %d %v", status, err)
	}
	want := []eval.Hit{{DocID: "d2", Score: 0.75}, {DocID: "d0", Score: 0.5}}
	if len(hits) != 2 || hits[0] != want[0] || hits[1] != want[1] {
		t.Errorf("hits %v, want %v", hits, want)
	}
	b := <-bodies
	pre, ok := b["prefetch"].([]any)
	if !ok || len(pre) != 2 || b["limit"].(float64) != 10 {
		t.Fatalf("hybrid body: %v", b)
	}
	sp := pre[0].(map[string]any)
	if sp["limit"].(float64) != 1000 || sp["using"] != "bm25" || len(sp["query"].(map[string]any)["indices"].([]any)) != 2 {
		t.Errorf("sparse prefetch: %v", sp)
	}
	dn := pre[1].(map[string]any)
	params := dn["params"].(map[string]any)
	if dn["limit"].(float64) != 100 || params["hnsw_ef"].(float64) != 50 || params["quantization"].(map[string]any)["oversampling"].(float64) != 2 {
		t.Errorf("dense prefetch: %v", dn)
	}
	if _, err := tg.body("q9", "", []float32{1}); err == nil {
		t.Error("a query without a sparse vector: no error")
	}
	if _, err := tg.body("q1", "", nil); err == nil {
		t.Error("a hybrid query without a vector: no error")
	}

	// -check's run, in eval.WriteRun's format.
	var run bytes.Buffer
	if err := tg.writeRun(&run, srv.URL, map[string]string{"q2": "", "q1": ""}, map[string][]float32{"q1": {1, 0}, "q2": {0, 1}}, "qd"); err != nil {
		t.Fatal(err)
	}
	wantRun := "q1 Q0 d2 1 0.750000 qd\nq1 Q0 d0 2 0.500000 qd\nq2 Q0 d2 1 0.750000 qd\nq2 Q0 d0 2 0.500000 qd\n"
	if run.String() != wantRun {
		t.Errorf("run:\n%s\nwant:\n%s", run.String(), wantRun)
	}
	got, err := eval.ReadRun(strings.NewReader(run.String()))
	if err != nil || !sameTop(want, got["q1"]) {
		t.Errorf("the run does not read back as -expect: %v %v", got, err)
	}
}

func TestQdrantTargetRefused(t *testing.T) {
	build, sparseDir := qdrantFixture(t)
	for name, c := range map[string]struct {
		o    qdrantOptions
		mode string
	}{
		"no collection":         {qdrantOptions{build: build, ef: 10}, "dense"},
		"no build":              {qdrantOptions{collection: "c", ef: 10}, "dense"},
		"bm25 mode":             {qdrantOptions{collection: "c", build: build, ef: 10}, "bm25"},
		"dense without ef":      {qdrantOptions{collection: "c", build: build}, "dense"},
		"hybrid without sparse": {qdrantOptions{collection: "c", build: build, ef: 10}, "hybrid"},
	} {
		if _, err := qdrantTarget(c.o, 10, c.mode); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := qdrantTarget(qdrantOptions{collection: "c", build: build, sparse: sparseDir}, 10, "sparse"); err != nil {
		t.Errorf("sparse without ef: %v", err)
	}
}

// TestRunQdrant drives a run against the fake Qdrant: the pool opens on
// /healthz and each response is checked against -expect through the target.
func TestRunQdrant(t *testing.T) {
	build, _ := qdrantFixture(t)
	srv := fakeQdrant(t, make(chan map[string]any))
	defer srv.Close()
	tg, err := qdrantTarget(qdrantOptions{collection: "c", build: build, ef: 10}, 10, "dense")
	if err != nil {
		t.Fatal(err)
	}
	qs, err := ordered(map[string]string{"q1": "", "q2": ""}, map[string][]float32{"q1": {1, 0}, "q2": {0, 1}}, 1, tg)
	if err != nil {
		t.Fatal(err)
	}
	l := load{
		url: srv.URL, queries: qs, k: 10, mode: "dense", target: tg,
		expect:    map[string][]eval.Hit{"q1": {{DocID: "d2", Score: 0.75}, {DocID: "d0", Score: 0.5}}, "q2": {{DocID: "d0", Score: 0.5}}},
		warmup:    100 * time.Millisecond,
		minWindow: 500 * time.Millisecond, maxWindow: 500 * time.Millisecond, minCount: 1,
		timeout: time.Second, conns: 2,
	}
	_, recs, err := l.run(100, 1)
	if err != nil {
		t.Fatal(err)
	}
	n := map[string][2]int{}
	for _, r := range recs {
		c := n[r.query]
		c[0]++
		if r.mismatch {
			c[1]++
		}
		if r.status != http.StatusOK {
			t.Fatalf("%s: status %d", r.query, r.status)
		}
		n[r.query] = c
	}
	if n["q1"][0] == 0 || n["q1"][1] != 0 || n["q2"][0] == 0 || n["q2"][1] != n["q2"][0] {
		t.Errorf("requests and mismatches per query: %v", n)
	}
}
