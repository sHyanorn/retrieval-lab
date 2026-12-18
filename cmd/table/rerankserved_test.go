package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRerankServedTablesMatchTheDocument(t *testing.T) {
	doc, err := os.ReadFile("../../docs/BENCHMARKS.md")
	if err != nil {
		t.Fatal(err)
	}
	got, err := rerankServedTables(string(doc), rerankServedFiles{m9: "../../results/s4/M9/results", perquery: "../../results/rerank/perquery"})
	if err != nil {
		t.Fatal(err)
	}
	if got != string(doc) {
		t.Fatal("the tables of Reranking served in docs/BENCHMARKS.md differ from those of results/s4/M9; run make rerank-served-table")
	}
}

// m9Copy copies round M9's results into a temporary directory and lets edit
// change m9.json before it is written.
func m9Copy(t *testing.T, edit func(map[string]any)) string {
	t.Helper()
	src, dir := "../../results/s4/M9/results", t.TempDir()
	for _, n := range []string{"minilm-all.json", "gte-all.json", "minilm-one.json", "gte-one.json"} {
		b, err := os.ReadFile(filepath.Join(src, n))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, n), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	var m map[string]any
	b, err := os.ReadFile(filepath.Join(src, "m9.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	edit(m)
	if b, err = json.Marshal(m); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "m9.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestRerankServedRefuses: a pass that failed its check, a missing pass, and
// an nDCG@10 that is not the one the pass's check read write no table.
func TestRerankServedRefuses(t *testing.T) {
	doc, err := os.ReadFile("../../docs/BENCHMARKS.md")
	if err != nil {
		t.Fatal(err)
	}
	passes := func(m map[string]any) []any { return m["passes"].([]any) }
	for _, c := range []struct {
		name, want string
		edit       func(map[string]any)
		perquery   string
	}{
		{"check failed", "did not pass its check", func(m map[string]any) { passes(m)[1].(map[string]any)["check"] = false }, ""},
		{"no pass", "no pass gte-one", func(m map[string]any) { m["passes"] = passes(m)[:3] }, ""},
		{"other per-query files", "its pass's check read", func(map[string]any) {}, "multifield"},
	} {
		dir := m9Copy(t, c.edit)
		pq := "../../results/rerank/perquery"
		if c.perquery != "" {
			// A per-query directory whose nq.hybrid.minilm-k10.tsv is another
			// run's file, with a manifest that names it.
			pq = t.TempDir()
			b, err := os.ReadFile("../../results/rerank/perquery/nq.multifield.minilm-k100.tsv")
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(pq, "nq.hybrid.minilm-k10.tsv"), b, 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(pq, "x.sha256"), []byte(hexSHA256(b)+"  nq.hybrid.minilm-k10.tsv\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		_, err := rerankServedTables(string(doc), rerankServedFiles{m9: dir, perquery: pq})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want an error with %q", c.name, err, c.want)
		}
	}
}

func hexSHA256(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}
