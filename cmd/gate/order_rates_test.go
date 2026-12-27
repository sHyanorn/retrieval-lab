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

// ofAnother returns how many queries of the qrels have more documents in the top
// 10 of run that the qrels list for one other query than for the query itself, and
// how many have a document there that they list for any.
func ofAnother(qrels eval.Qrels, run eval.Run) (n, of int) {
	queries := map[string][]string{}
	for qid, judged := range qrels {
		for doc := range judged {
			queries[doc] = append(queries[doc], qid)
		}
	}
	for qid := range qrels {
		held := map[string]int{}
		for _, h := range eval.Ranked(run[qid])[:min(10, len(run[qid]))] {
			for _, q := range queries[h.DocID] {
				held[q]++
			}
		}
		if len(held) > 0 {
			of++
			if slices.Max(slices.Collect(maps.Values(held))) > held[qid] {
				n++
			}
		}
	}
	return n, of
}

// TestAnswersOfOtherQueries measures what D104 registers: the two numbers of
// ofAnother for the answers of an _msearch in the order of the queries, and for a
// queries.json whose keys were sorted after the searches were sent. The order sent is that of the qrels file. The qrels are those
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
