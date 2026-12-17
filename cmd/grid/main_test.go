package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sHyanorn/vecindex/hnsw"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/fusion"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

const (
	testDim   = 8
	testModel = "test/model"
)

var words = strings.Fields("apple banana cherry delta echo fig grape hotel india juliet kilo lima mike")

func vector(r *rand.Rand) []float32 {
	v := make([]float32, testDim)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	return v
}

// testBuild writes a BEIR dataset of n documents and 40 judged test
// queries, builds it with graphs 1, 2 and 3, and writes two sets of query
// vectors, the second near the first, as an int8 encoder's would be.
func testBuild(t *testing.T, n int) (data, build, ref, int8Vecs string) {
	t.Helper()
	r := rand.New(rand.NewPCG(5, 6))
	data, vectors := t.TempDir(), t.TempDir()
	var corpus, qs bytes.Buffer
	qrels := "query-id\tcorpus-id\tscore\n"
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
	var qids []string
	var qv, qv8 []float32
	for i := range 40 {
		id := fmt.Sprintf("q%02d", i)
		line, err := json.Marshal(map[string]string{"_id": id, "text": words[r.IntN(len(words))] + " " + words[r.IntN(len(words))]})
		if err != nil {
			t.Fatal(err)
		}
		qs.Write(append(line, '\n'))
		for range 1 + r.IntN(3) {
			qrels += fmt.Sprintf("%s\td%03d\t%d\n", id, r.IntN(n), 1+r.IntN(2))
		}
		qids = append(qids, id)
		v := vector(r)
		qv = append(qv, v...)
		for _, x := range v {
			qv8 = append(qv8, x+float32(r.NormFloat64())/20)
		}
	}
	files := map[string]string{"corpus.jsonl": corpus.String(), "queries.jsonl": qs.String(), "qrels/test.tsv": dedupe(qrels)}
	for name, body := range files {
		if err := os.MkdirAll(filepath.Dir(filepath.Join(data, name)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(data, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := dense.WriteFaissFlat(vectors, ids, vecs, testDim); err != nil {
		t.Fatal(err)
	}
	build = filepath.Join(t.TempDir(), "build")
	if _, err := store.Build(data, vectors, build, testModel, []uint64{1, 2, 3}, hnsw.Config{M: 4, EfConstruction: 20, Workers: 1}); err != nil {
		t.Fatal(err)
	}
	ref, int8Vecs = t.TempDir(), t.TempDir()
	if err := dense.WriteFaissFlat(ref, qids, qv, testDim); err != nil {
		t.Fatal(err)
	}
	if err := dense.WriteFaissFlat(int8Vecs, qids, qv8, testDim); err != nil {
		t.Fatal(err)
	}
	return data, build, ref, int8Vecs
}

// dedupe drops repeated judgements of one document for one query.
func dedupe(qrels string) string {
	seen := map[string]bool{}
	var out []string
	for _, line := range strings.SplitAfter(qrels, "\n") {
		f := strings.Split(line, "\t")
		if len(f) == 3 && seen[f[0]+"\t"+f[1]] {
			continue
		}
		if len(f) == 3 {
			seen[f[0]+"\t"+f[1]] = true
		}
		out = append(out, line)
	}
	return strings.Join(out, "")
}

func readGrid(t *testing.T, path string) map[selection.Config]map[string]float64 {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	g, err := selection.ReadGrid(f)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// TestGridEqualsSearcher requires every value of the grid to be the nDCG@10
// of what cmd/serve's searcher returns for that configuration, query and
// graph, and the reference to be that of the exact runs.
func TestGridEqualsSearcher(t *testing.T) {
	data, build, ref, int8Vecs := testBuild(t, 300)
	queries, err := beir.TestQueries(data)
	if err != nil {
		t.Fatal(err)
	}
	qrels, err := beir.Qrels(data, "test")
	if err != nil {
		t.Fatal(err)
	}
	efs := []int{10, 40, 100, 1000}
	out := t.TempDir()
	all := []dense.Code{dense.Float32, dense.Int8, dense.Binary}
	for _, enc := range []struct{ name, vecs string }{{"float32", ""}, {"int8", int8Vecs}} {
		o := options{dir: build, model: testModel, data: data, reference: ref, queries: enc.vecs, encoder: enc.name, out: out,
			codes: all, seeds: []uint64{1, 2, 3}, efs: efs, workers: 3}
		if err := run(o); err != nil {
			t.Fatal(err)
		}
	}
	f, err := os.Open(filepath.Join(out, "reference.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	qids, denseRef, hybridRef, err := selection.ReadReference(f)
	f.Close() //nolint:errcheck // read-only
	if err != nil {
		t.Fatal(err)
	}
	if len(qids) != len(queries) {
		t.Fatalf("reference of %d queries, want %d", len(qids), len(queries))
	}
	refVecs, _, err := readVectors(ref, qids)
	if err != nil {
		t.Fatal(err)
	}
	vecs8, _, err := readVectors(int8Vecs, qids)
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, code := range all {
		for _, seed := range []uint64{1, 2, 3} {
			st, err := store.Open(build, testModel, testDim, seed, code)
			if err != nil {
				t.Fatal(err)
			}
			for _, enc := range []string{"float32", "int8"} {
				grid := readGrid(t, filepath.Join(out, fmt.Sprintf("%s-%s-%d.tsv", enc, code, seed)))
				want := configs(enc, code, efs)
				if len(grid) != len(want) {
					t.Fatalf("%s-%s-%d: %d configurations, want %d", enc, code, seed, len(grid), len(want))
				}
				for _, c := range want {
					cfg := serve.Config{EF: c.EF, DenseDepth: max(c.DenseDepth, 1), BM25Depth: max(c.BM25Depth, 1), Code: code}
					s, err := serve.NewSearcher(st, nil, cfg, 1)
					if err != nil {
						t.Fatal(err)
					}
					for _, q := range qids {
						v := refVecs[q]
						if enc == "int8" {
							v = vecs8[q]
						}
						req := serve.Request{Query: queries[q], Vector: v, K: serve.MaxK, Mode: "hybrid"}
						if c.DenseDepth == 0 {
							req.K, req.Mode = 10, "dense"
						}
						hits, _, err := s.Search(context.Background(), req)
						if err != nil {
							t.Fatal(err)
						}
						if got, want := grid[c][q], ndcg(qrels[q], hits); got != want {
							t.Fatalf("%v, build %d, query %s: grid %v, searcher %v", c, seed, q, got, want)
						}
						checked++
					}
				}
				if enc == "int8" && grid[selection.Config{Encoder: "int8", Code: string(code), EF: 10}] != nil {
					t.Error("the int8 encoder's grid holds the dense tier")
				}
			}
			if code == dense.Float32 && seed == 1 {
				bm := eval.Run{}
				exact := eval.Run{}
				for _, q := range qids {
					if bm[q], err = st.BM25.Search(queries[q], serve.MaxK); err != nil {
						t.Fatal(err)
					}
					exact[q] = st.Dense.Search(refVecs[q], serve.MaxK)
				}
				hybrid := fusion.RRF([]eval.Run{bm, exact}, []int{1000, 1000}, 60, 1000)
				for _, q := range qids {
					dr, hr := ndcg(qrels[q], exact[q]), ndcg(qrels[q], hybrid[q])
					if denseRef[q] != dr || hybridRef[q] != hr {
						t.Fatalf("reference of %s: %v %v, want %v %v", q, denseRef[q], hybridRef[q], dr, hr)
					}
				}
			}
			st.Close() //nolint:errcheck // read-only
		}
	}
	// The grid must not be trivial: some configuration loses on some query.
	g := readGrid(t, filepath.Join(out, "float32-binary-1.tsv"))
	lost := false
	for c, m := range g {
		for q, v := range m {
			r := hybridRef[q]
			if c.DenseDepth == 0 {
				r = denseRef[q]
			}
			lost = lost || v != r
		}
	}
	if !lost || checked == 0 {
		t.Fatalf("no configuration differs from the reference (%d values checked)", checked)
	}
}

func TestRunRejects(t *testing.T) {
	o := options{encoder: "int8", workers: 1}
	if err := run(o); err == nil || !strings.Contains(err.Error(), "-queries") {
		t.Fatalf("int8 without its vectors: %v", err)
	}
	o.encoder = "bf16"
	if err := run(o); err == nil {
		t.Fatal("an unknown encoder ran")
	}
	if err := run(options{encoder: "float32", workers: 0}); err == nil || !strings.Contains(err.Error(), "-workers") {
		t.Fatalf("no workers: %v", err)
	}
	if err := parseLists(&options{}, "float32", "1", "20,10"); err == nil {
		t.Fatal("descending -efs accepted")
	}
}
