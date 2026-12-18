package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/selection"
)

// timeInto runs the command with -time and the fake scorer s, writing the
// records into out/times.tsv, and returns its summary.
func timeInto(t *testing.T, s scorer, data, firstRun, sums, depths, out string, threads, queries int, check string) (map[string]any, error) {
	t.Helper()
	c := config{model: minilm, data: data, firsts: []string{firstRun + "@" + depths}, sums: []string{sums},
		threads: threads, timeOut: filepath.Join(out, "times.tsv"), queries: queries, check: check}
	var stdout bytes.Buffer
	err := timeRun(c, &stdout, func(config) (scorer, error) { return s, nil })
	var sum map[string]any
	if stdout.Len() > 0 {
		if jerr := json.Unmarshal(stdout.Bytes(), &sum); jerr != nil {
			t.Fatal(jerr)
		}
	}
	return sum, err
}

// TestTimeRecords: each query of the sample, in the order of D021's halves,
// has a line per depth whose tokens are those of its first k candidates
// ("text d0NN", 9 tokens each) and whose time does not fall as k rises;
// -queries 1 times the first query of that order alone.
func TestTimeRecords(t *testing.T) {
	data, run, sums := dataset(t, 30)
	a, b := selection.Split([]string{"q1", "q2"})
	order := slices.Concat(a, b)
	for _, n := range []int{0, 1} {
		out := t.TempDir()
		sum, err := timeInto(t, &fake{}, data, run, sums, "5,10", out, 2, n, "")
		if err != nil {
			t.Fatal(err)
		}
		lines := strings.Split(strings.TrimSpace(string(read(t, filepath.Join(out, "times.tsv")))), "\n")
		if lines[0] != "qid\tk\ttokens\tns\tworker\tstart_ns" {
			t.Fatalf("header %q", lines[0])
		}
		want := order
		if n == 1 {
			want = order[:1]
		}
		var got []string
		for i := 1; i < len(lines); i += 2 {
			f5, f10 := strings.Split(lines[i], "\t"), strings.Split(lines[i+1], "\t")
			got = append(got, f5[0])
			ns5, err5 := strconv.ParseInt(f5[3], 10, 64)
			ns10, err10 := strconv.ParseInt(f10[3], 10, 64)
			if err := errors.Join(err5, err10); err != nil {
				t.Fatal(err)
			}
			if f5[0] != f10[0] || f5[1] != "5" || f10[1] != "10" || f5[2] != "45" || f10[2] != "90" || ns10 < ns5 {
				t.Errorf("lines %q and %q", lines[i], lines[i+1])
			}
		}
		if !slices.Equal(got, want) {
			t.Errorf("-queries %d: queries %v, want %v", n, got, want)
		}
		if sum["queries"].(float64) != float64(len(want)) || sum["threads"].(float64) != 2 {
			t.Errorf("summary %v", sum)
		}
		d := sum["depths"].([]any)
		if len(d) != 2 || d[1].(map[string]any)["k"].(float64) != 10 || d[1].(map[string]any)["tokens_mean"].(float64) != 90 {
			t.Errorf("depths %v", d)
		}
	}
}

// TestTimeCheck: the timed queries pass against the per-query files of a
// rerank of the same first stage, and fail with errCheck when a query's
// tokens there differ or when their logits move its nDCG@10.
func TestTimeCheck(t *testing.T) {
	data, run, sums := dataset(t, 30)
	ref := t.TempDir()
	if err := rerankInto(t, &fake{}, data, run, sums, "5,10", ref, 1, ""); err != nil {
		t.Fatal(err)
	}
	perQuery := filepath.Join(ref, "perquery")
	sum, err := timeInto(t, &fake{}, data, run, sums, "5,10", t.TempDir(), 2, 0, perQuery)
	if err != nil {
		t.Fatalf("the same reranking: %v", err)
	}
	if c := sum["check"].(map[string]any); c["passes"] != true {
		t.Fatalf("check %v", c)
	}
	// d004 is relevant to q1 and its 5th candidate: first by its logit.
	_, err = timeInto(t, &fake{logits: map[string]float32{"text d004": 5}}, data, run, sums, "5,10", t.TempDir(), 2, 0, perQuery)
	if !errors.Is(err, errCheck) {
		t.Errorf("logits that move nDCG@10: %v, want errCheck", err)
	}
	k10 := filepath.Join(perQuery, "toy.first.minilm-k10.tsv")
	b := read(t, k10)
	if err := os.WriteFile(k10, bytes.Replace(b, []byte("\t90\t"), []byte("\t91\t"), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = timeInto(t, &fake{}, data, run, sums, "5,10", t.TempDir(), 2, 0, perQuery)
	if !errors.Is(err, errCheck) {
		t.Errorf("tokens that differ: %v, want errCheck", err)
	}
}
