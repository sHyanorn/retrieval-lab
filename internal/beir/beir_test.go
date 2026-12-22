package beir

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func TestReadQrelsAcceptsCRLF(t *testing.T) {
	in := "query-id\tcorpus-id\tscore\r\nq1\td1\t2\r\nq1\td2\t-1\r\nq2\td1\t0\r\n"
	got, err := readQrels(strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	want := eval.Qrels{"q1": {"d1": 2, "d2": -1}, "q2": {"d1": 0}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestReadQrelsRejectsDuplicatesAndMissingHeader(t *testing.T) {
	for _, in := range []string{
		"query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td1\t2\n",
		"q1\td1\t1\n",
	} {
		if _, err := readQrels(strings.NewReader(in)); err == nil {
			t.Errorf("want an error for %q", in)
		}
	}
}

func TestCorpusAndQueries(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("corpus.jsonl", `{"_id": "d1", "title": "T", "text": "a ’b", "metadata": {"x": 1}}`+"\n"+
		`{"_id": "d2", "title": "", "text": "c"}`+"\n")
	write("queries.jsonl", `{"_id": "q1", "text": "what?", "metadata": {}}`+"\n")

	var docs []Doc
	if err := Corpus(dir, func(d Doc) error { docs = append(docs, d); return nil }); err != nil {
		t.Fatal(err)
	}
	want := []Doc{{ID: "d1", Title: "T", Text: "a ’b"}, {ID: "d2", Text: "c"}}
	if !reflect.DeepEqual(docs, want) {
		t.Fatalf("corpus: got %v, want %v", docs, want)
	}
	q, err := Queries(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(q, map[string]string{"q1": "what?"}) {
		t.Fatalf("queries: got %v", q)
	}
}

// A query of the test qrels that queries.jsonl lacks is an error that names
// it: left out, it would score 0 without a word. A query the qrels lack is
// not returned.
func TestTestQueriesNamesAMissingQuery(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "qrels"), 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(name, s string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("qrels/test.tsv", "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n")
	write("queries.jsonl", `{"_id": "q1", "text": "one"}`+"\n"+`{"_id": "q3", "text": "three"}`+"\n")
	if q, err := TestQueries(dir); err == nil || err.Error() != "query q2 is in the qrels but not in queries.jsonl" {
		t.Fatalf("got %v, %v", q, err)
	}
	write("queries.jsonl", `{"_id": "q1", "text": "one"}`+"\n"+`{"_id": "q2", "text": "two"}`+"\n"+`{"_id": "q3", "text": "three"}`+"\n")
	if q, err := TestQueries(dir); err != nil || !reflect.DeepEqual(q, map[string]string{"q1": "one", "q2": "two"}) {
		t.Fatalf("got %v, %v", q, err)
	}
}
