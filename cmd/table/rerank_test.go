package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func TestNearestRank(t *testing.T) {
	var hundred []int64
	for i := range 100 {
		hundred = append(hundred, int64(i+1))
	}
	for _, c := range []struct {
		sorted []int64
		p      int
		want   int64
	}{
		{hundred, 50, 50}, {hundred, 99, 99}, {[]int64{1, 2, 3}, 50, 2}, {[]int64{1, 2, 3}, 99, 3}, {[]int64{7}, 99, 7},
	} {
		if got := nearestRank(c.sorted, c.p); got != c.want {
			t.Errorf("p%d of %d values = %d, want %d", c.p, len(c.sorted), got, c.want)
		}
	}
}

func TestOutcome(t *testing.T) {
	for _, c := range []struct {
		lo, hi   float64
		positive bool
		want     string
	}{
		{0.01, 0.02, true, "confirmed"}, {-0.02, -0.01, true, "contradicted"}, {-0.01, 0.01, true, "unresolved"},
		{0, 0.02, true, "unresolved"}, {-0.02, -0.01, false, "confirmed"}, {0.01, 0.02, false, "contradicted"},
		{-0.02, 0, false, "unresolved"},
	} {
		if got := outcome(diff{lo: c.lo, hi: c.hi}, c.positive); got != c.want {
			t.Errorf("[%v, %v], positive %v: %q, want %q", c.lo, c.hi, c.positive, got, c.want)
		}
	}
}

func TestBeirAgreement(t *testing.T) {
	for _, c := range []struct {
		first, ce float64
		want      string
	}{
		{delta(0.6600, 0.665), 0, "passes"}, {delta(0.6600, 0.665), delta(0.6829, 0.688), "fails"},
		{delta(0.6700, 0.665), delta(0.6930, 0.688), "passes"}, {delta(0.6599, 0.665), 0, "not applied"},
	} {
		if got := beirAgreement(c.first, c.ce); got != c.want {
			t.Errorf("%v, %v: %q, want %q", c.first, c.ce, got, c.want)
		}
	}
}

const rerankDoc = `x
<!-- multifield -->
<!-- /multifield -->
<!-- rerank-beir -->
<!-- /rerank-beir -->
<!-- rerank-hybrid -->
<!-- /rerank-hybrid -->
<!-- rerank-gain -->
<!-- /rerank-gain -->
<!-- rerank-expected -->
<!-- /rerank-expected -->
<!-- rerank-cost -->
<!-- /rerank-cost -->
`

// writeStage writes dir/name.tsv and a manifest that names it, as
// cmd/rerank does.
func writeStage(t *testing.T, dir, name string, qs ...eval.StageQuery) {
	t.Helper()
	var b bytes.Buffer
	if err := eval.WriteStageQueries(&b, qs); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name+".tsv"), b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	h := sha256.Sum256(b.Bytes())
	line := hex.EncodeToString(h[:]) + "  " + name + ".tsv\n"
	if err := os.WriteFile(filepath.Join(dir, name+".sha256"), []byte(line), 0o644); err != nil {
		t.Fatal(err)
	}
}

// rerankFixture writes anchors for SciFact alone, its BM25 multifield and
// MiniLM k 100 per-query files and its hybrid's, and BGE-base's.
func rerankFixture(t *testing.T) (dir, beirAnchors, mfAnchors, bge string) {
	t.Helper()
	dir = t.TempDir()
	beirAnchors, mfAnchors, bge = filepath.Join(dir, "beir.tsv"), filepath.Join(dir, "mf.tsv"), filepath.Join(dir, "bge")
	for path, text := range map[string]string{
		beirAnchors: "dataset\tbm25\tbm25_ce\nscifact\t0.665\t0.688\n",
		mfAnchors:   "dataset\tndcg_cut_10\trecall_100\nscifact\t0.6647\t0.9076\n",
		filepath.Join(bge, "scifact", "exact.tsv"): "qid\tndcg_cut_10\trecall_100\tunjudged_10\tfound_10\tof_10\tfound_100\tof_100\nq1\t0.5\t1\t0\t0\t0\t0\t0\nq2\t0.6\t1\t0\t0\t0\t0\t0\n",
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeStage(t, dir, "scifact.multifield",
		eval.StageQuery{QID: "q1", NDCG10: 0.6, Recall: [4]float64{0, 0, 0, 1}},
		eval.StageQuery{QID: "q2", NDCG10: 0.7, Recall: [4]float64{0, 0, 0, 0.5}})
	writeStage(t, dir, "scifact.multifield.minilm-k100",
		eval.StageQuery{QID: "q1", NDCG10: 0.7, Tokens: 100, FLOPs: 2e9},
		eval.StageQuery{QID: "q2", NDCG10: 0.8, Tokens: 300, FLOPs: 4e9})
	writeStage(t, dir, "scifact.hybrid",
		eval.StageQuery{QID: "q1", NDCG10: 0.5, Recall: [4]float64{0.25, 0.5, 0.75, 1}},
		eval.StageQuery{QID: "q2", NDCG10: 0.7, Recall: [4]float64{0.25, 0.5, 0.75, 1}})
	return dir, beirAnchors, mfAnchors, bge
}

func TestRerankTables(t *testing.T) {
	dir, beirAnchors, mfAnchors, bge := rerankFixture(t)
	got, err := rerankTables(rerankDoc, beirAnchors, mfAnchors, dir, bge)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"| scifact | 0.6647 | 0.6500 | -0.0147 | 0.9076 | 0.7500 | -0.1576 | outside 0.005 |\n",
		"| scifact | BM25 multifield | 0.665 | 0.6500 | -0.0150 | 0.7500 | 0.688 | 0.7500 | +0.0620 | not applied |\n",
		"| scifact | 0.5500 | 0.6000 | 0.2500 | 0.5000 | 0.7500 | 1.0000 | not run | not run | not run | not run | not run |\n",
		"| scifact | +0.1000 [+0.1000, +0.1000] | not run | not run | not run | not run | not run | not run | not run |\n",
		"| (a) MiniLM k 100 over the hybrid gains over the hybrid on NQ | not run | |\n",
		"| MiniLM | BM25 multifield | 100 | scifact | 2 | 200.0 | 100 | 300 | 3.00 |\n",
		"| MiniLM | hybrid | 20 | scifact | not run |\n",
		"| gte | hybrid | 20 | scifact | not run |\n",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("tables lack %q:\n%s", want, got)
		}
	}
}

func TestRerankTablesRefuseOtherQueries(t *testing.T) {
	dir, beirAnchors, mfAnchors, bge := rerankFixture(t)
	writeStage(t, dir, "scifact.hybrid.minilm-k20", eval.StageQuery{QID: "q1", NDCG10: 1})
	if _, err := rerankTables(rerankDoc, beirAnchors, mfAnchors, dir, bge); err == nil || !strings.Contains(err.Error(), "different queries") {
		t.Fatalf("a reranked run of other queries: %v", err)
	}
}

func TestRerankTablesRefuseFilesNotInManifests(t *testing.T) {
	for _, tc := range []struct{ name, manifest string }{
		{"changed", "scifact.hybrid.sha256"},
		{"unlisted", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, beirAnchors, mfAnchors, bge := rerankFixture(t)
			path := filepath.Join(dir, "scifact.hybrid.tsv")
			if tc.manifest == "" {
				if err := os.Remove(filepath.Join(dir, "scifact.hybrid.sha256")); err != nil {
					t.Fatal(err)
				}
			} else {
				raw, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, bytes.Replace(raw, []byte("0.7"), []byte("0.8"), 1), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := rerankTables(rerankDoc, beirAnchors, mfAnchors, dir, bge); err == nil || !strings.Contains(err.Error(), "manifest") {
				t.Fatalf("a per-query file its manifest does not name: %v", err)
			}
		})
	}
}

func TestReadManifestsRefusesTwoSums(t *testing.T) {
	dir := t.TempDir()
	for name, h := range map[string]string{"a.sha256": strings.Repeat("0", 64), "b.sha256": strings.Repeat("1", 64)} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(h+"  x.tsv\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := readManifests(dir); err == nil || !strings.Contains(err.Error(), "another manifest") {
		t.Fatalf("one file with two SHA-256s: %v", err)
	}
}
