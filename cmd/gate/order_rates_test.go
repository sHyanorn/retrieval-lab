package main

import (
	"bufio"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// ofAnother returns how many queries of run hold more documents that the qrels
// list for one other query than documents that they list for the query itself.
func ofAnother(qrels eval.Qrels, run eval.Run) int {
	queries, n := map[string][]string{}, 0
	for qid, judged := range qrels {
		for doc := range judged {
			queries[doc] = append(queries[doc], qid)
		}
	}
	for qid, hits := range run {
		held := map[string]int{}
		for _, h := range hits {
			for _, q := range queries[h.DocID] {
				held[q]++
			}
		}
		if len(held) > 0 && slices.Max(slices.Collect(maps.Values(held))) > held[qid] {
			n++
		}
	}
	return n
}

// TestAnswersOfOtherQueries measures what D104 registers: the queries of a run
// for which ofAnother counts, with the answers of an _msearch in the order of the
// queries, and with those of a queries.json whose keys were sorted after the
// searches were sent. The order sent is that of the qrels file. The qrels are those
// of the dataset, "given", or the top 10 of one of the six runs with the grade 0
// where the dataset's do not list the document. It writes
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
	for sc := bufio.NewScanner(f); sc.Scan(); {
		if qid, _, _ := strings.Cut(sc.Text(), " "); !slices.Contains(sent[max(0, len(sent)-1):], qid) {
			sent = append(sent, qid)
		}
	}
	if len(sent) != len(c.qids) {
		t.Fatalf("%d runs of lines for %d queries", len(sent), len(c.qids))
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
	out := "dataset\trun\tqrels\tlength\tqueries\tin_order\tmoved\tsorted\n"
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
			for _, length := range []int{10, 100} {
				right, wrong := eval.Run{}, eval.Run{}
				for i, qid := range sent {
					hits := c.runs[s][index[qid]]
					hits = hits[:min(length, len(hits))]
					right[qid], wrong[c.qids[i]] = hits, hits
				}
				out += fmt.Sprintf("%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\n", c.name, s, judged, length, len(sent), ofAnother(qrels, right), moved, ofAnother(qrels, wrong))
			}
		}
	}
	if err := os.WriteFile(filepath.Join(verdictResults, "msearch-order-"+c.name+".tsv"), []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
}
