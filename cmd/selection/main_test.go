package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

// The queries and values of the fixture in internal/selection: half A is
// d and c, half B is b and a. A configuration that misses a query's
// relevant document on a build scores 0 there.
var (
	d      = 1 / math.Log2(3)
	qids   = []string{"a", "b", "c", "d"}
	hybrid = selection.Reference{"a": d, "b": 1, "c": d, "d": d}
	exact  = selection.Reference{"a": 1, "b": 1, "c": 1, "d": 1}
)

func cfg(enc, code string, ef, dd, bd int) selection.Config {
	return selection.Config{Encoder: enc, Code: code, EF: ef, DenseDepth: dd, BM25Depth: bd}
}

// writeGrids writes the grid files of one encoder: P (code float32) misses
// a on build 1 at ef 10, Q (code int8) misses c on build 2 at ef 10, both
// match the reference at ef 20, binary misses everything, and the dense
// tier of the float32 encoder reaches the exact run from ef 20.
func writeGrids(t *testing.T, dir, enc string) {
	t.Helper()
	for _, code := range []string{"float32", "int8", "binary"} {
		for build := 1; build <= selection.Builds; build++ {
			var cfgs []selection.Config
			var values [][]float64
			add := func(c selection.Config, ref selection.Reference, miss string) {
				v := make([]float64, len(qids))
				for i, q := range qids {
					if code != "binary" && q != miss {
						v[i] = ref[q]
					}
				}
				cfgs, values = append(cfgs, c), append(values, v)
			}
			for _, ef := range []int{10, 20} {
				miss := ""
				switch {
				case ef == 10 && code == "float32" && build == 1:
					miss = "a"
				case ef == 10 && code == "int8" && build == 2:
					miss = "c"
				}
				add(cfg(enc, code, ef, 10, 100), hybrid, miss)
				if enc == "float32" {
					denseMiss := ""
					if ef == 10 {
						denseMiss = "d"
					}
					add(cfg(enc, code, ef, 0, 0), exact, denseMiss)
				}
			}
			f, err := os.Create(filepath.Join(dir, fmt.Sprintf("%s-%s-%d.tsv", enc, code, build)))
			if err != nil {
				t.Fatal(err)
			}
			if err := selection.WriteGrid(f, qids, cfgs, values); err != nil {
				t.Fatal(err)
			}
			f.Close() //nolint:errcheck // written
		}
	}
	f, err := os.Create(filepath.Join(dir, "reference.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	if err := selection.WriteReference(f, qids, exact, hybrid); err != nil {
		t.Fatal(err)
	}
	f.Close() //nolint:errcheck // written
}

// writeTimes writes cmd/serve -times records of half A, d then c, every
// pass alike: whole times total and searches the stages without the
// encoder.
func writeTimes(t *testing.T, path string, dNS, cNS, encodeNS int64) {
	writeTimesOver(t, path, dNS, cNS, encodeNS, 0)
}

// writeTimesOver adds overhead to each request's whole time beyond its
// stages.
func writeTimesOver(t *testing.T, path string, dNS, cNS, encodeNS, overhead int64) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	enc := json.NewEncoder(f)
	for p := range selection.Passes {
		for q, ns := range map[string]int64{"d": dNS, "c": cNS} {
			name := strings.TrimSuffix(strings.TrimSuffix(filepath.Base(path), ".jsonl"), ".text")
			if err := enc.Encode(serve.TimeRecord{Config: name, Seed: 1, Pass: p, Query: q, Total: ns + encodeNS + overhead, Encode: encodeNS, BM25: ns - 1, Fuse: 1}); err != nil {
				t.Fatal(err)
			}
		}
	}
	f.Close() //nolint:errcheck // written
}

// fakeBuild writes files of the names store.Files lists, of distinct sizes,
// and the encoders' model files.
func fakeBuild(t *testing.T, model string) (build, assets string) {
	t.Helper()
	build, assets = t.TempDir(), t.TempDir()
	sizes := map[string]int{store.Model: 11, store.IDs: 13, store.Vectors: 1000, store.Graph(1): 300, store.Int8Range: 64,
		store.Int8Codes: 250, store.BinaryCodes: 40, store.BM25 + "/index": 500}
	for name, n := range sizes {
		if err := os.MkdirAll(filepath.Dir(filepath.Join(build, name)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(build, name), make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	m := dense.Models[model]
	for name, n := range map[string]int{m.ONNX: 4000, m.ONNXInt8: 1000} {
		if err := os.MkdirAll(filepath.Dir(filepath.Join(assets, name)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(assets, name), make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return build, assets
}

func result(t *testing.T, o options) Result {
	t.Helper()
	if err := run(o); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(o.out)
	if err != nil {
		t.Fatal(err)
	}
	var r Result
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

func near(got, want float64) bool { return math.Abs(got-want) <= 1e-14 }

func TestSelection(t *testing.T) {
	const model = "BAAI/bge-base-en-v1.5"
	grid, times := t.TempDir(), t.TempDir()
	writeGrids(t, grid, "float32")
	writeGrids(t, grid, "int8")
	build, assets := fakeBuild(t, model)
	o := options{grid: grid, times: times, dir: build, model: model, assets: assets, out: filepath.Join(t.TempDir(), "out.json")}

	// The finalists alone need no times.
	o.tier, o.finalistsOnly = "hybrid", true
	r := result(t, o)
	if len(r.Finalists) != 2 || r.Finalists[0].Config != "float32-float32-ef10-d10-b100" || r.Finalists[1].Config != "float32-int8-ef20-d10-b100" || r.Selected != nil {
		t.Fatalf("finalists %+v", r)
	}
	o.finalistsOnly = false

	// Hybrid: P/10 at 5,000 ns beats Q/20 at 6,000; on B it loses d/6.
	writeTimes(t, filepath.Join(times, "float32-float32-ef10-d10-b100.jsonl"), 4000, 6000, 0)
	writeTimes(t, filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), 2000, 10000, 0)
	r = result(t, o)
	if r.Selected == nil || r.Selected.Config != "float32-float32-ef10-d10-b100" || r.Selected.TimeNS != 5000 || r.QueriesA != 2 || r.QueriesB != 2 {
		t.Fatalf("hybrid selected %+v", r.Selected)
	}
	// Its whole time in process: the mean of 4,000 and 6,000 and, of two
	// queries, the p99 is the second by nearest rank.
	if r.MeanNS != 5000 || r.P99NS != 6000 {
		t.Fatalf("hybrid in process: mean %d, p99 %d, want 5000 and 6000", r.MeanNS, r.P99NS)
	}
	if b := r.B; b == nil || !near(b.Loss, d/6) || !near(b.Low, 0) || !near(b.High, d/3) || !near(b.Build1, d/2) || !b.Above || b.Draws != 10000 || b.Seed != 20261111 {
		t.Fatalf("hybrid B report %+v", r.B)
	}

	// Equal times: the float32 code reads fewer bytes than the int8 code.
	writeTimes(t, filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), 4000, 6000, 0)
	if r = result(t, o); r.Selected.Config != "float32-float32-ef10-d10-b100" || r.Selected.Bytes != 11+13+1000+300+500 {
		t.Fatalf("tie selected %+v", r.Selected)
	}
	writeTimes(t, filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), 2000, 10000, 0)

	// End to end: within each encoder by the searches, P/10 for both; whole,
	// the int8 encoder's is faster.
	o.tier = "e2e"
	// Whole times of the float32 encoder's finalists rank the other way,
	// which must not matter within the encoder.
	writeTimesOver(t, filepath.Join(times, "float32-float32-ef10-d10-b100.jsonl"), 4000, 6000, 0, 3000)
	writeTimes(t, filepath.Join(times, "int8-float32-ef10-d10-b100.jsonl"), 4000, 6000, 0)
	writeTimes(t, filepath.Join(times, "int8-int8-ef20-d10-b100.jsonl"), 2000, 10000, 0)
	writeTimes(t, filepath.Join(times, "float32-float32-ef10-d10-b100.text.jsonl"), 4000, 6000, 9000)
	writeTimes(t, filepath.Join(times, "int8-float32-ef10-d10-b100.text.jsonl"), 4000, 6000, 3000)
	r = result(t, o)
	if r.Selected == nil || r.Selected.Config != "int8-float32-ef10-d10-b100" || r.WholeNS != 8000 || r.Selected.TimeNS != 5000 || r.Selected.Bytes != 1824+1000 {
		t.Fatalf("e2e selected %+v, whole %d", r.Selected, r.WholeNS)
	}
	if len(r.Finalists) != 4 {
		t.Fatalf("e2e finalists %+v", r.Finalists)
	}
	// From the text: 7,000 and 9,000 ns whole.
	if r.MeanNS != 8000 || r.P99NS != 9000 {
		t.Fatalf("e2e in process: mean %d, p99 %d, want 8000 and 9000", r.MeanNS, r.P99NS)
	}
	// Its stages from the text, every pass alike: d 7,000 ns and c 9,000.
	wantStages := map[string]Spread{"encode": {3000, 3000, 3000}, "bm25": {4999, 4999, 4999}, "hnsw": {}, "fusion": {1, 1, 1}, "total": {8000, 8000, 8000}}
	if !maps.Equal(r.Stages, wantStages) {
		t.Fatalf("e2e stages %+v, want %+v", r.Stages, wantStages)
	}
	if want := (3*d + 1) / 4; math.Abs(r.ExactNDCG10-want) > 1e-15 {
		t.Fatalf("e2e exact nDCG@10 %v, want %v", r.ExactNDCG10, want)
	}

	// Dense: one family per code; ef 20 is the smallest at δ, untimed.
	o.tier, o.code, o.times = "dense", "int8", ""
	r = result(t, o)
	if r.Selected == nil || r.Selected.Config != "float32-int8-ef20" || r.Selected.TimeNS != 0 || r.B.Loss != 0 || r.B.Above {
		t.Fatalf("dense selected %+v, B %+v", r.Selected, r.B)
	}
	if r.ExactNDCG10 != 1 || r.Stages != nil {
		t.Fatalf("dense exact nDCG@10 %v, stages %v", r.ExactNDCG10, r.Stages)
	}
	o.code = "binary"
	if r = result(t, o); !r.None || r.Selected != nil || r.B != nil {
		t.Fatalf("binary, which misses everything: %+v", r)
	}

	// Times with the vector given that hold an encoding stage are refused.
	o.tier, o.times = "hybrid", times
	writeTimes(t, filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), 2000, 10000, 5)
	if err := run(o); err == nil || !strings.Contains(err.Error(), "encoding time") {
		t.Fatalf("encoded times with the vector given: %v", err)
	}
	writeTimes(t, filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), 2000, 10000, 0)

	// A file timed with another configuration or graph is refused.
	b, err := os.ReadFile(filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{
		strings.ReplaceAll(string(b), `"seed":1`, `"seed":2`),
		strings.ReplaceAll(string(b), `ef20`, `ef100`),
	} {
		if err := os.WriteFile(filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), []byte(bad), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := run(o); err == nil || !strings.Contains(err.Error(), "want float32-int8-ef20-d10-b100 on graph 1") {
			t.Fatalf("times of another configuration: %v", err)
		}
	}
	writeTimes(t, filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), 2000, 10000, 0)

	// A times file of both halves is refused.
	f, err := os.OpenFile(filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	json.NewEncoder(f).Encode(serve.TimeRecord{Config: "float32-int8-ef20-d10-b100", Seed: 1, Pass: 1, Query: "a", Total: 1}) //nolint:errcheck // checked below
	f.Close()                                                                                                                 //nolint:errcheck // written
	if err := run(o); err == nil || !strings.Contains(err.Error(), "not in half A") {
		t.Fatalf("B's query in the times: %v", err)
	}
}

// TestNeed: missing times are listed, every one at once, and the run
// writes nothing; once they are there it selects.
func TestNeed(t *testing.T) {
	const model = "BAAI/bge-base-en-v1.5"
	grid, times := t.TempDir(), t.TempDir()
	writeGrids(t, grid, "float32")
	writeGrids(t, grid, "int8")
	build, assets := fakeBuild(t, model)
	o := options{grid: grid, times: times, dir: build, model: model, assets: assets, tier: "e2e", out: filepath.Join(t.TempDir(), "out.json")}
	want := func(lines ...string) {
		t.Helper()
		err := run(o)
		var need errNeed
		if !errors.As(err, &need) || !slices.Equal(need, lines) {
			t.Fatalf("need %v (%v), want %v", need, err, lines)
		}
		if _, err := os.Stat(o.out); !errors.Is(err, fs.ErrNotExist) {
			t.Fatalf("%s written with times missing", o.out)
		}
	}
	// First the finalists' times, all four.
	want("need float32-float32-ef10-d10-b100 vector", "need float32-int8-ef20-d10-b100 vector",
		"need int8-float32-ef10-d10-b100 vector", "need int8-int8-ef20-d10-b100 vector")
	writeTimes(t, filepath.Join(times, "float32-float32-ef10-d10-b100.jsonl"), 4000, 6000, 0)
	writeTimes(t, filepath.Join(times, "float32-int8-ef20-d10-b100.jsonl"), 2000, 10000, 0)
	writeTimes(t, filepath.Join(times, "int8-float32-ef10-d10-b100.jsonl"), 4000, 6000, 0)
	writeTimes(t, filepath.Join(times, "int8-int8-ef20-d10-b100.jsonl"), 2000, 10000, 0)
	// Then both winners' from the text in one go, and only the one missing.
	want("need float32-float32-ef10-d10-b100 text", "need int8-float32-ef10-d10-b100 text")
	writeTimes(t, filepath.Join(times, "int8-float32-ef10-d10-b100.text.jsonl"), 4000, 6000, 3000)
	want("need float32-float32-ef10-d10-b100 text")
	writeTimes(t, filepath.Join(times, "float32-float32-ef10-d10-b100.text.jsonl"), 4000, 6000, 9000)
	if r := result(t, o); r.Selected == nil || r.Selected.Config != "int8-float32-ef10-d10-b100" {
		t.Fatalf("selected %+v", r.Selected)
	}

	// The dense tier with -times needs its selected configuration's.
	o.tier, o.code = "dense", "int8"
	if err := os.Remove(o.out); err != nil {
		t.Fatal(err)
	}
	want("need float32-int8-ef20 vector")
	writeTimes(t, filepath.Join(times, "float32-int8-ef20.jsonl"), 1000, 3000, 0)
	if r := result(t, o); r.MeanNS != 2000 || r.P99NS != 3000 {
		t.Fatalf("dense in process: mean %d, p99 %d, want 2000 and 3000", r.MeanNS, r.P99NS)
	}
}
