// Command bm25 indexes a BEIR dataset (once) and writes the BM25 flat run
// for its test queries: the top 1000 per query, in TREC format. It prints
// the index statistics as JSON. It evaluates the queries with MaxScore, or
// with -exhaustive with the array accumulator; both write the same run file
// (D023). With -bleve-scoring it ranks with Bleve's own BM25 instead, for
// the reference row of the alignment table. With -multifield it indexes and
// ranks as BM25 multifield (D042) instead. -keep-self keeps the hit whose
// document ID is the query's, which the runs leave out by default; without
// it, a query whose own document the qrels judge relevant is an error (D074),
// and stderr says for how many queries the run left it out (D075). The index
// holds the SHA-256 of the corpus.jsonl it was built from, and one built from
// another corpus, or without it, is an error.
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/blevesearch/bleve/v2/search"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func main() {
	data := flag.String("data", "", "BEIR dataset directory")
	indexPath := flag.String("index", "", "index directory; built from -data if it does not exist")
	out := flag.String("run", "", "output run file")
	k := flag.Int("k", 1000, "hits per query")
	exhaustive := flag.Bool("exhaustive", false, "evaluate with the array accumulator instead of MaxScore")
	bleveScoring := flag.Bool("bleve-scoring", false, "rank with Bleve's BM25 (reference only)")
	multifield := flag.Bool("multifield", false, "index and rank as BM25 multifield, title and text as two fields")
	keepSelf := flag.Bool("keep-self", false, "keep the query's own document in its hits")
	flag.Parse()
	if *exhaustive && *bleveScoring || *multifield && (*exhaustive || *bleveScoring) {
		fmt.Fprintln(os.Stderr, "bm25: -exhaustive, -bleve-scoring and -multifield exclude each other")
		os.Exit(2)
	}
	if err := run(*data, *indexPath, *out, *k, *exhaustive, *bleveScoring, *multifield, *keepSelf, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "bm25:", err)
		os.Exit(1)
	}
}

// run writes the run and prints the index statistics; it says on log for
// how many queries the run left out their own document.
func run(data, indexPath, out string, k int, exhaustive, bleveScoring, multifield, keepSelf bool, log io.Writer) error {
	queries, err := beir.TestQueries(data)
	if err != nil {
		return err
	}
	if !keepSelf {
		qrels, err := beir.Qrels(data, "test")
		if err != nil {
			return err
		}
		if err := eval.CheckSelf(qrels); err != nil {
			return err
		}
	}
	// Taken before the build reads the corpus, so that a corpus that changes
	// meanwhile gives an index of another corpus.
	sum, err := corpusSum(data)
	if err != nil {
		return err
	}
	corpus := func(fn func(beir.Doc) error) error { return beir.Corpus(data, fn) }
	_, err = os.Stat(indexPath)
	build := errors.Is(err, os.ErrNotExist)

	var (
		searchFn func(string, int) ([]eval.Hit, error)
		tag      string
		stats    any
	)
	if multifield {
		var x *bm25.Multifield
		if build {
			x, err = bm25.BuildMultifield(indexPath, corpus)
		} else {
			x, err = bm25.OpenMultifield(indexPath)
		}
		if err != nil {
			return err
		}
		defer x.Close() //nolint:errcheck // read-only after the build
		searchFn, tag, stats = x.Search, "bm25-multifield", x.Stats()
	} else {
		var x *bm25.Index
		if build {
			x, err = bm25.Build(indexPath, corpus)
		} else {
			x, err = bm25.Open(indexPath)
		}
		if err != nil {
			return err
		}
		defer x.Close() //nolint:errcheck // read-only after the build
		searchFn, tag, stats = x.Search, "bm25-flat", x.Stats()
		if exhaustive {
			searchFn = x.SearchExhaustive
		}
		if bleveScoring {
			// Bleve's BM25 parameters are package variables; use Anserini's.
			search.BM25_k1, search.BM25_b = 0.9, 0.4
			searchFn, tag = x.SearchBleve, "bleve-bm25"
		}
	}

	if build {
		err = os.WriteFile(filepath.Join(indexPath, sumFile), []byte(sum+"\n"), 0o644)
	} else {
		err = checkSum(indexPath, data, sum)
	}
	if err != nil {
		return err
	}

	f, err := os.Create(out)
	if err != nil {
		return err
	}
	runQueries := eval.RunQueries
	if keepSelf {
		runQueries = eval.RunQueriesKeepingSelf
	}
	w := bufio.NewWriter(f)
	left, err := runQueries(w, searchFn, queries, k, tag)
	if err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if left > 0 {
		if _, err := fmt.Fprintf(log, "bm25: left out of %d queries' hits the document whose ID is the query's; give -keep-self to keep it\n", left); err != nil {
			return err
		}
	}
	return json.NewEncoder(os.Stdout).Encode(stats)
}

// sumFile is the file of an index directory that holds the SHA-256 of the
// corpus.jsonl the index was built from.
const sumFile = "corpus.sha256"

// corpusSum returns the SHA-256 of data's corpus.jsonl in hexadecimal.
func corpusSum(data string) (string, error) {
	f, err := os.Open(filepath.Join(data, "corpus.jsonl"))
	if err != nil {
		return "", err
	}
	defer f.Close() //nolint:errcheck // read-only
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// checkSum returns an error unless the index holds sum, the SHA-256 of
// data's corpus.jsonl.
func checkSum(indexPath, data, sum string) error {
	const rebuild = "delete it and run the same command again to rebuild it"
	b, err := os.ReadFile(filepath.Join(indexPath, sumFile))
	if errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("the index %s does not hold the SHA-256 of the corpus it was built from; %s", indexPath, rebuild)
	}
	if err != nil {
		return err
	}
	if string(b) != sum+"\n" {
		return fmt.Errorf("the index %s was built from another corpus than %s; %s", indexPath, filepath.Join(data, "corpus.jsonl"), rebuild)
	}
	return nil
}
