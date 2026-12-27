package main

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// TestAnswersOfOtherQueries measures what D104 registers: the two numbers of
// ofAnother for the answers of an _msearch in the order of the queries, and for a
// queries.json whose keys were sorted after the searches were sent. The order sent
// is that in which the qrels file first names the queries. The qrels are those of
// the dataset, "given", or the top 10 of one of the six runs with the grade 0 where
// the dataset's do not list the document. It writes
// results/gate-verdicts/msearch-order-SET.tsv:
//
//	RL_MSEARCH_ORDER=../retrieval-lab-data/unjudged/nfcorpus go test -run TestAnswersOfOtherQueries -v ./cmd/gate
func TestAnswersOfOtherQueries(t *testing.T) {
	dir := os.Getenv("RL_MSEARCH_ORDER")
	if dir == "" {
		t.Skip("set RL_MSEARCH_ORDER to a directory of runs to measure the order of D104")
	}
	c := readCollection(t, dir)
	f, err := os.Open(filepath.Join(dir, "qrels.txt"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	var sent []string
	seen := map[string]bool{}
	for sc := bufio.NewScanner(f); sc.Scan(); {
		if qid, _, _ := strings.Cut(sc.Text(), " "); !seen[qid] {
			seen[qid], sent = true, append(sent, qid)
		}
	}
	index := map[string]int{}
	for i, qid := range c.qids { // sorted
		index[qid] = i
	}
	moved := 0
	for i, qid := range sent {
		if c.qids[i] != qid {
			moved++
		}
	}
	out := "dataset\trun\tqrels\tqueries\tin_order\tof\tmoved\tsorted\tof_sorted\n"
	for _, judged := range append([]string{"given"}, c.systems...) {
		qrels := c.full
		if judged != "given" {
			qrels = eval.Qrels{}
			for i, qid := range c.qids {
				if known := firstJudged(c.full[qid], c.runs[judged][i], 10); known != nil {
					qrels[qid] = known
				}
			}
		}
		for _, s := range c.systems {
			right, wrong := eval.Run{}, eval.Run{}
			for i, qid := range sent {
				hits := c.runs[s][index[qid]]
				right[qid], wrong[c.qids[i]] = hits, hits
			}
			n, of := ofAnother(qrels, right)
			nSorted, ofSorted := ofAnother(qrels, wrong)
			out += fmt.Sprintf("%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\n", c.name, s, judged, len(sent), n, of, moved, nSorted, ofSorted)
		}
	}
	if err := os.WriteFile(filepath.Join(verdictResults, "msearch-order-"+c.name+".tsv"), []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestStatedOrder holds D104's table to the files, and the line of the check to
// it: no run in the right order reaches it, and each with sorted keys does.
func TestStatedOrder(t *testing.T) {
	doc := strings.ReplaceAll(string(document(t, "docs/DECISIONS.md")), "\r\n", "\n")
	for set, name := range map[string]string{"scidocs": "SCIDOCS", "wands": "WANDS", "esci": "ESCI", "scifact": "SciFact", "nfcorpus": "NFCorpus", "arguana": "ArguAna", "fiqa": "FiQA"} {
		b, err := os.ReadFile(filepath.Join(verdictResults, "msearch-order-"+set+".tsv"))
		if err != nil {
			t.Fatal(err)
		}
		given, pooled, sorted := 0.0, 0.0, 100.0
		for _, line := range strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")[1:] {
			f := strings.Split(line, "\t")
			var v [6]float64 // the queries, those that count and of how many, those moved, and the two with sorted keys
			for i := range v {
				if v[i], err = strconv.ParseFloat(f[3+i], 64); err != nil {
					t.Fatal(err)
				}
			}
			if share := 100 * v[1] / v[2]; f[2] == "given" {
				given = max(given, share)
			} else {
				pooled = max(pooled, share)
			}
			sorted = min(sorted, 100*v[4]/v[5])
		}
		if max(given, pooled) > 85 || sorted <= 85 {
			t.Errorf("%s: up to %.1f%% and %.1f%% in the right order, from %.1f%% with sorted keys", name, given, pooled, sorted)
		}
		if row := fmt.Sprintf("| %s | %.1f%% | %.1f%% | %.1f%% |\n", name, given, pooled, sorted); !strings.Contains(doc, row) {
			t.Errorf("docs/DECISIONS.md does not say %q", row)
		}
	}
}
