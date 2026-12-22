package main

import (
	"bufio"
	"bytes"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// ownData writes, under a temporary directory, a corpus of one's own whose
// document and query IDs are both numbers, four documents and three
// queries, with the lines of qrels/test.tsv given, and returns the
// directory. Query 1 finds document 1 alone, query 2 document 2 and query 3
// document 4.
func ownData(t *testing.T, qrels string) string {
	t.Helper()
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
		"qrels/test.tsv": "query-id\tcorpus-id\tscore\n" + qrels,
	} {
		if err := os.WriteFile(filepath.Join(data, name), []byte(c), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return data
}

// The qrels judge relevant to queries 1 and 2 the documents of their own
// IDs, and to query 3 document 4. Leaving out each query's own document would
// score them 0, 0 and 1, an nDCG@10 of 0.3333 where every query finds its
// relevant document first.
func TestQueriesWhoseOwnDocumentIsRelevant(t *testing.T) {
	data := ownData(t, "1\t1\t1\n2\t2\t1\n3\t4\t1\n")
	dir := t.TempDir()
	out := filepath.Join(dir, "bm25.run")
	err := run(data, filepath.Join(dir, "index"), out, 1000, false, false, false, false, io.Discard)
	if want := "the qrels judge relevant to 2 queries the document whose ID is the query's, which the run leaves out: 1, 2; give -keep-self to keep it"; err == nil || err.Error() != want {
		t.Fatalf("without -keep-self: %v, want %q", err, want)
	}
	if err := run(data, filepath.Join(dir, "index"), out, 1000, false, false, false, true, io.Discard); err != nil {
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

// When the qrels leave a query's own document unjudged or judge it 0, the
// run leaves it out and says for how many queries: here queries 1 and 2,
// whose hits held their own documents; query 3's did not.
func TestQueriesWhoseOwnDocumentIsLeftOut(t *testing.T) {
	data := ownData(t, "1\t3\t1\n2\t2\t0\n3\t4\t1\n")
	dir := t.TempDir()
	var log bytes.Buffer
	if err := run(data, filepath.Join(dir, "index"), filepath.Join(dir, "bm25.run"), 1000, false, false, false, false, &log); err != nil {
		t.Fatal(err)
	}
	if want := "bm25: left out of 2 queries' hits the document whose ID is the query's; give -keep-self to keep it\n"; log.String() != want {
		t.Fatalf("stderr %q, want %q", log.String(), want)
	}
	log.Reset()
	if err := run(data, filepath.Join(dir, "index"), filepath.Join(dir, "bm25.run"), 1000, false, false, false, true, &log); err != nil || log.Len() != 0 {
		t.Fatalf("-keep-self: %v, stderr %q", err, log.String())
	}
}

// An index built from another corpus is an error that names it and says how
// to rebuild it: with a document added to the corpus, a run on the old index
// would never find it. So is an index that does not hold its corpus's
// SHA-256, as one built before it was recorded. Built again, the index finds
// the new document, and a run on the same corpus uses the index as it is.
func TestIndexOfAnotherCorpus(t *testing.T) {
	for _, multifield := range []bool{false, true} {
		data, dir := ownData(t, "1\t1\t1\n2\t2\t1\n3\t4\t1\n"), t.TempDir()
		index, out, corpus := filepath.Join(dir, "index"), filepath.Join(dir, "bm25.run"), filepath.Join(data, "corpus.jsonl")
		bm25 := func() error { return run(data, index, out, 1000, false, false, multifield, true, io.Discard) }
		if err := bm25(); err != nil {
			t.Fatal(err)
		}
		if err := bm25(); err != nil {
			t.Fatalf("multifield %v, the same corpus: %v", multifield, err)
		}
		f, err := os.OpenFile(corpus, os.O_APPEND|os.O_WRONLY, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.WriteString(`{"_id": "5", "title": "Ristretto", "text": "A short espresso."}` + "\n"); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(out); err != nil {
			t.Fatal(err)
		}
		want := fmt.Sprintf("the index %s was built from another corpus than %s; delete it and run the same command again to rebuild it", index, corpus)
		if err := bm25(); err == nil || err.Error() != want {
			t.Fatalf("multifield %v, a document added: %v, want %q", multifield, err, want)
		}
		if err := os.Remove(filepath.Join(index, "corpus.sha256")); err != nil {
			t.Fatal(err)
		}
		want = fmt.Sprintf("the index %s does not hold the SHA-256 of the corpus it was built from; delete it and run the same command again to rebuild it", index)
		if err := bm25(); err == nil || err.Error() != want {
			t.Fatalf("multifield %v, no SHA-256: %v, want %q", multifield, err, want)
		}
		if _, err := os.Stat(out); !os.IsNotExist(err) {
			t.Fatalf("multifield %v: a run was written from a stale index", multifield)
		}
		if err := os.RemoveAll(index); err != nil {
			t.Fatal(err)
		}
		if err := bm25(); err != nil {
			t.Fatal(err)
		}
		if b, err := os.ReadFile(out); err != nil || !strings.Contains(string(b), "1 Q0 5 ") {
			t.Fatalf("multifield %v, built again: %v, document 5 is not in\n%s", multifield, err, b)
		}
	}
}

// -k on the command line is the number of hits written per query: query 1
// matches documents 1, 2 and 3.
func TestDepthFlag(t *testing.T) {
	data, dir := ownData(t, "1\t1\t1\n"), t.TempDir()
	if err := os.WriteFile(filepath.Join(data, "queries.jsonl"), []byte(`{"_id": "1", "text": "espresso green orange"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	args, flags := os.Args, flag.CommandLine
	defer func() { os.Args, flag.CommandLine = args, flags }()
	for k, want := range map[string]int{"1": 1, "2": 2, "1000": 3} {
		out := filepath.Join(dir, k+".run")
		flag.CommandLine = flag.NewFlagSet("bm25", flag.PanicOnError)
		os.Args = []string{"bm25", "-data", data, "-index", filepath.Join(dir, "index"), "-run", out, "-keep-self", "-k", k}
		main()
		b, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		if got := bytes.Count(b, []byte("\n")); got != want {
			t.Errorf("-k %s: %d hits, want %d\n%s", k, got, want, b)
		}
	}
}
