package main

import (
	"bufio"
	"os"
	"path/filepath"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// A corpus of one's own whose document and query IDs are both numbers: the
// qrels judge relevant to queries 1 and 2 the documents of their own IDs,
// and to query 3 document 4. Leaving out each query's own document would
// score them 0, 0 and 1, an nDCG@10 of 0.3333 where every query finds its
// relevant document first.
func TestQueriesWhoseOwnDocumentIsRelevant(t *testing.T) {
	data := t.TempDir()
	if err := os.Mkdir(filepath.Join(data, "qrels"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]string{
		"corpus.jsonl": `{"_id": "1", "title": "Espresso", "text": "Espresso forces hot water through ground coffee."}
{"_id": "2", "title": "Green tea", "text": "Green tea leaves are steamed or pan fired."}
{"_id": "3", "title": "Orange juice", "text": "Orange juice is pressed from oranges."}
{"_id": "4", "title": "Cocoa", "text": "Roasted cocoa beans make chocolate."}
`,
		"queries.jsonl":  `{"_id": "1", "text": "espresso"}` + "\n" + `{"_id": "2", "text": "green tea"}` + "\n" + `{"_id": "3", "text": "chocolate"}` + "\n",
		"qrels/test.tsv": "query-id\tcorpus-id\tscore\n1\t1\t1\n2\t2\t1\n3\t4\t1\n",
	} {
		if err := os.WriteFile(filepath.Join(data, name), []byte(c), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	dir := t.TempDir()
	out := filepath.Join(dir, "bm25.run")
	err := run(data, filepath.Join(dir, "index"), out, 1000, false, false, false, false)
	if want := "the qrels judge relevant to 2 queries the document whose ID is the query's, which the run leaves out: 1, 2; give -keep-self to keep it"; err == nil || err.Error() != want {
		t.Fatalf("without -keep-self: %v, want %q", err, want)
	}
	if err := run(data, filepath.Join(dir, "index"), out, 1000, false, false, false, true); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	r, err := eval.ReadRun(bufio.NewReader(f))
	if err != nil {
		t.Fatal(err)
	}
	qrels, err := beir.Qrels(data, "test")
	if err != nil {
		t.Fatal(err)
	}
	if got := eval.Mean(eval.Evaluate(qrels, r)).NDCG10; got != 1 {
		t.Fatalf("-keep-self: nDCG@10 %.4f, want 1", got)
	}
}
