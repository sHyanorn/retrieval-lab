package dense

import (
	"encoding/json"
	"math"
	"os"
	"path"
	"path/filepath"
	"slices"
	"testing"
)

// refFiles are the files of encode/queryref.py's output for model name:
// testdata/serving/<base>.json, written with --limit 3 --extra on NFCorpus,
// and, when RL_QUERY_REF names a directory, every <base>.*.json in it.
func refFiles(t *testing.T, name string) []string {
	t.Helper()
	base := path.Base(name)
	files := []string{filepath.Join("testdata", "serving", base+".json")}
	if dir := os.Getenv("RL_QUERY_REF"); dir != "" {
		more, err := filepath.Glob(filepath.Join(dir, base+".*.json"))
		if err != nil || len(more) == 0 {
			t.Fatalf("RL_QUERY_REF %s holds no %s.*.json", dir, base)
		}
		files = append(files, more...)
	}
	return files
}

// TestServingEncoders checks each model of Models against the reference of
// encode/queryref.py, the model at its revision in sentence-transformers on
// the CPU: the same tokens, every component within 1e-4 (the tolerance of
// Anserini's test, D009) and a cosine of at least 0.9999 (D012).
func TestServingEncoders(t *testing.T) {
	dir := modelDir(t)
	for name, m := range Models {
		t.Run(path.Base(name), func(t *testing.T) {
			e, err := m.Open(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close() //nolint:errcheck // test cleanup
			for _, file := range refFiles(t, name) {
				raw, err := os.ReadFile(file)
				if err != nil {
					t.Fatal(err)
				}
				var ref struct {
					Model    string
					Examples []struct {
						ID, Text string
						Tokens   []int64
						Vector   []float32
					}
				}
				if err := json.Unmarshal(raw, &ref); err != nil {
					t.Fatal(err)
				}
				if ref.Model != name {
					t.Fatalf("%s is of model %q", file, ref.Model)
				}
				worst, lowest := 0.0, 1.0
				for _, ex := range ref.Examples {
					if got := e.Tokens(m.Query(ex.Text)); !slices.Equal(got, ex.Tokens) {
						t.Errorf("%s, query %s: tokens %v, want %v", file, ex.ID, got, ex.Tokens)
						continue
					}
					got, err := e.Encode(m.Query(ex.Text))
					if err != nil {
						t.Fatal(err)
					}
					if len(got) != len(ex.Vector) {
						t.Fatalf("%s, query %s: %d components, want %d", file, ex.ID, len(got), len(ex.Vector))
					}
					diff := 0.0
					for i := range got {
						diff = max(diff, math.Abs(float64(got[i]-ex.Vector[i])))
					}
					cos := cosine(got, ex.Vector)
					worst, lowest = max(worst, diff), min(lowest, cos)
					if diff > 1e-4 || cos < 0.9999 {
						t.Errorf("%s, query %s: largest difference %.3g, cosine %.7f", file, ex.ID, diff, cos)
					}
				}
				t.Logf("%s: %d queries, largest difference %.3g, lowest cosine %.9f", file, len(ref.Examples), worst, lowest)
			}
		})
	}
}

// int8Floor is the lowest cosine TestInt8Encoders accepts between a model's
// int8 and float32 encoders: a guard against regressions, such as a wrong
// file or a wrong pooling, not a bound on the int8 encoders' error, which
// D039 reports as measured. It is the lowest cosine measured on the test
// queries of seven datasets, rounded down to two decimals: 0.9726, Arctic's
// on ArguAna. BGE's and mxbai's are still to be measured.
const int8Floor = 0.97

// TestInt8Encoders encodes the queries of each model's reference file with
// its int8 and float32 encoders and requires a cosine of at least int8Floor
// between them. A model whose int8 file is not in RL_MODEL_DIR is skipped,
// unless RL_REQUIRE_INT8 is set: CI downloads no int8 model and quantizes
// none (D039), so there the test is skipped; `make int8-assets` writes the
// files for a local run. MiniLM's int8 encoder pooled by [CLS] instead of
// the mean must fail the floor.
func TestInt8Encoders(t *testing.T) {
	dir := modelDir(t)
	for name, m := range Models {
		t.Run(path.Base(name), func(t *testing.T) {
			if _, err := os.Stat(filepath.Join(dir, m.ONNXInt8)); err != nil {
				if os.Getenv("RL_REQUIRE_INT8") != "" {
					t.Fatal(err)
				}
				t.Skipf("%v: CI has no int8 models (D039); make int8-assets writes them", err)
			}
			f32, err := m.Open(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer f32.Close() //nolint:errcheck // test cleanup
			q := m.Int8()
			if m.Pooling == Mean {
				q.Pooling = CLS
				if lowest := lowestCosine(t, dir, name, q, f32); lowest >= int8Floor {
					t.Errorf("int8 pooled by [CLS]: lowest cosine %.6f passes the floor", lowest)
				}
				q.Pooling = Mean
			}
			if lowest := lowestCosine(t, dir, name, q, f32); lowest < int8Floor {
				t.Errorf("lowest cosine %.6f, below %v", lowest, int8Floor)
			} else {
				t.Logf("lowest cosine %.6f", lowest)
			}
		})
	}
}

// lowestCosine encodes the queries of name's reference file with model q and
// with the float32 encoder f32 and returns their lowest cosine.
func lowestCosine(t *testing.T, dir, name string, q Model, f32 *Encoder) float64 {
	t.Helper()
	e, err := q.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close() //nolint:errcheck // test cleanup
	raw, err := os.ReadFile(refFiles(t, name)[0])
	if err != nil {
		t.Fatal(err)
	}
	var ref struct{ Examples []struct{ Text string } }
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	lowest := 1.0
	for _, ex := range ref.Examples {
		a, err := e.Encode(q.Query(ex.Text))
		if err != nil {
			t.Fatal(err)
		}
		b, err := f32.Encode(q.Query(ex.Text))
		if err != nil {
			t.Fatal(err)
		}
		lowest = min(lowest, cosine(a, b))
	}
	return lowest
}
