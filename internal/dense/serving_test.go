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
