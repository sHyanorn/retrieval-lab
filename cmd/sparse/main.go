// Command sparse writes BM25 flat as sparse vectors for Qdrant (D027, D060)
// into a new directory: docs.sparse, every row's vector of the build
// directory, in its row order (internal/sparse's file); terms.txt, the term
// of each index, one a line; queries.jsonl, each test query's vector; and
// exact.run, the top k of the exact sparse search of every test query and
// every further document whose score lies within -tie-ulps float32 steps of
// the kth's (D061; the rounds pass topcheck's -ulps), its
// scores printed as the shortest decimals that read back as the same
// float32, so that the check of D060 can count float32 steps between them.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/sparse"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

// Query is a line of queries.jsonl.
type Query struct {
	ID string `json:"id"`
	sparse.Vector
}

func main() {
	log.SetFlags(0)
	build := flag.String("build", "", "build directory of cmd/build: its rows and its BM25 index")
	index := flag.String("index", "", "BM25 index, in place of the build directory's")
	data := flag.String("data", "", "BEIR dataset directory of the test queries")
	out := flag.String("out", "", "output directory, which must not exist")
	k := flag.Int("k", 1000, "hits per query of exact.run, and every further hit of the kth's score")
	tieULPs := flag.Int("tie-ulps", 0, "also keep after the kth every hit within this many float32 steps of its score; the check's -ulps")
	tag := flag.String("tag", "sparse", "run tag of exact.run")
	flag.Parse()
	if *build == "" || *data == "" || *out == "" {
		log.Fatal("usage: sparse -build DIR -data DIR -out DIR [-index DIR] [-k N] [-tie-ulps U]")
	}
	if *k < 1 || *tieULPs < 0 {
		log.Fatal("-k must be at least 1 and -tie-ulps at least 0")
	}
	if err := run(*build, *index, *data, *out, *k, *tieULPs, *tag); err != nil {
		log.Fatal(err)
	}
}

func run(build, indexDir, data, out string, k, tieULPs int, tag string) error {
	if indexDir == "" {
		indexDir = filepath.Join(build, store.BM25)
	}
	rows, err := store.ReadIDs(build)
	if err != nil {
		return err
	}
	queries, err := beir.TestQueries(data)
	if err != nil {
		return err
	}
	x, err := bm25.Open(indexDir)
	if err != nil {
		return err
	}
	defer x.Close() //nolint:errcheck // read-only
	docs, terms, err := sparse.Docs(x, rows)
	if err != nil {
		return err
	}
	if err := os.Mkdir(out, 0o755); err != nil {
		return err
	}
	if err := write(filepath.Join(out, "docs.sparse"), func(w *bufio.Writer) error { return sparse.Write(w, docs) }); err != nil {
		return err
	}
	if err := write(filepath.Join(out, "terms.txt"), func(w *bufio.Writer) error {
		for _, t := range terms {
			if _, err := w.WriteString(t + "\n"); err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		return err
	}
	ix := sparse.NewIndexer(terms)
	qids := slices.Sorted(maps.Keys(queries))
	vecs := make([]sparse.Vector, len(qids))
	for i, q := range qids {
		vecs[i] = ix.Query(x, queries[q])
	}
	if err := write(filepath.Join(out, "queries.jsonl"), func(w *bufio.Writer) error {
		enc := json.NewEncoder(w)
		for i, q := range qids {
			if err := enc.Encode(Query{q, vecs[i]}); err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		return err
	}
	p, err := sparse.Invert(docs, rows)
	if err != nil {
		return err
	}
	return write(filepath.Join(out, "exact.run"), func(w *bufio.Writer) error {
		for i, q := range qids {
			if err := WriteRun(w, q, p.SearchTies(vecs[i], k, tieULPs), tag); err != nil {
				return err
			}
		}
		return nil
	})
}

// WriteRun writes hits as a run's lines, each score the shortest decimal
// that reads back as the same float32.
func WriteRun(w *bufio.Writer, qid string, hits []eval.Hit, tag string) error {
	for i, h := range hits {
		if _, err := fmt.Fprintf(w, "%s Q0 %s %d %s %s\n", qid, h.DocID, i+1, strconv.FormatFloat(h.Score, 'g', -1, 32), tag); err != nil {
			return err
		}
	}
	return nil
}

func write(path string, fn func(*bufio.Writer) error) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	if err := fn(w); err != nil {
		f.Close() //nolint:errcheck // the write error is the one to report
		return err
	}
	if err := w.Flush(); err != nil {
		f.Close() //nolint:errcheck // the write error is the one to report
		return err
	}
	return f.Close()
}
