// Command qdrant builds and searches the Qdrant comparator (D027, D060).
//
// qdrant upload creates a collection, uploads the rows of a build directory
// (point ID = row) with, given -sparse, BM25 flat's sparse vectors of
// cmd/sparse, waits until Qdrant has indexed them, and prints a JSON summary:
// the seconds from the request that creates the collection to the last
// upload and to the collection ready (with -index, every dense vector in an
// HNSW index), with the collection's description then.
//
// qdrant run sends every test query alone, one after another, and writes the
// hits as a run file, each score the shortest decimal that reads back as the
// same float32. Its runs over the ef grid give the loss that D021 selects by.
// The answer cmd/load compares each response under load with (BENCHMARKS.md,
// Load) is the run cmd/load -target qdrant -check writes, its scores printed
// with six decimals as sameTop compares them; this run's scores, printed
// otherwise, would not match.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/qdrant"
	"github.com/sHyanorn/retrieval-lab/internal/sparse"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) < 2 {
		log.Fatal("usage: qdrant upload|run [flags]")
	}
	var err error
	switch os.Args[1] {
	case "upload":
		err = upload(os.Args[2:])
	case "run":
		err = runQueries(os.Args[2:])
	default:
		err = fmt.Errorf("unknown command %q: want upload or run", os.Args[1])
	}
	if err != nil {
		log.Fatal(err)
	}
}

func client(url string) qdrant.Client {
	return qdrant.Client{URL: url, HTTP: &http.Client{Timeout: 10 * time.Minute}}
}

// Summary is what upload prints.
type Summary struct {
	Collection string       `json:"collection"`
	Code       qdrant.Code  `json:"code"`
	Points     int          `json:"points"`
	Sparse     bool         `json:"sparse"`
	UploadedS  float64      `json:"uploaded_s"`
	ReadyS     float64      `json:"ready_s"` // ready, and with -index every dense vector in an HNSW index
	DenseIndex qdrant.Index `json:"dense_index"`
	Info       qdrant.Info  `json:"info"`
}

func upload(args []string) error {
	fs := flag.NewFlagSet("upload", flag.ExitOnError)
	url := fs.String("url", "http://localhost:6333", "Qdrant's base URL")
	name := fs.String("collection", "", "collection, replaced if it exists")
	build := fs.String("build", "", "build directory of cmd/build: its rows")
	code := fs.String("code", "float32", "float32, int8 or binary")
	sparseDir := fs.String("sparse", "", "output directory of cmd/sparse, for a hybrid collection")
	threads := fs.Int("threads", 8, "HNSW indexing threads")
	batch := fs.Int("batch", 256, "points per upsert")
	uploaders := fs.Int("uploaders", 8, "upserts at a time")
	index := fs.Bool("index", true, "wait until every dense vector is in an HNSW index")
	threshold := fs.Int("indexing-threshold", 0, "Qdrant's indexing threshold in KB; 0 for its default (tests only)")
	wait := fs.Duration("wait", 6*time.Hour, "the longest wait for the collection")
	fs.Parse(args) //nolint:errcheck // ExitOnError
	if *name == "" || *build == "" {
		return fmt.Errorf("upload needs -collection and -build")
	}
	if *batch < 1 || *uploaders < 1 || *threads < 1 {
		return fmt.Errorf("-batch, -uploaders and -threads must be at least 1")
	}
	ids, vecs, dim, err := store.ReadRows(*build)
	if err != nil {
		return err
	}
	var docs []sparse.Vector
	if *sparseDir != "" {
		f, err := os.Open(filepath.Join(*sparseDir, "docs.sparse"))
		if err != nil {
			return err
		}
		docs, err = sparse.Read(f)
		f.Close() //nolint:errcheck // read-only
		if err != nil {
			return err
		}
		if len(docs) != len(ids) {
			return fmt.Errorf("%d sparse vectors for %d rows", len(docs), len(ids))
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), *wait)
	defer cancel()
	c := client(*url)
	col := qdrant.Collection{Dim: dim, Code: qdrant.Code(*code), Sparse: docs != nil, IndexingThreshold: *threshold}
	start := time.Now()
	if err := c.Create(ctx, *name, col, *threads); err != nil {
		return err
	}
	batches := make(chan []qdrant.Point)
	errs := make(chan error, *uploaders)
	var wg sync.WaitGroup
	for range *uploaders {
		wg.Go(func() {
			for pts := range batches {
				if err := c.Upsert(ctx, *name, pts); err != nil {
					errs <- err
					cancel()
					for range batches {
					}
					return
				}
			}
		})
	}
	for lo := 0; lo < len(ids) && ctx.Err() == nil; lo += *batch {
		hi := min(lo+*batch, len(ids))
		pts := make([]qdrant.Point, 0, hi-lo)
		for r := lo; r < hi; r++ {
			p := qdrant.Point{Row: r, Vector: vecs[r*dim : (r+1)*dim]}
			if docs != nil {
				p.Sparse = &docs[r]
			}
			pts = append(pts, p)
		}
		batches <- pts
	}
	close(batches)
	wg.Wait()
	close(errs)
	if err := <-errs; err != nil {
		return err
	}
	s := Summary{Collection: *name, Code: col.Code, Points: len(ids), Sparse: col.Sparse, UploadedS: time.Since(start).Seconds()}
	in, ix, err := c.Wait(ctx, *name, int64(len(ids)), *index, time.Second)
	if err != nil {
		return err
	}
	s.ReadyS = time.Since(start).Seconds()
	s.DenseIndex = ix
	s.Info = in
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(s)
}

func runQueries(args []string) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	url := fs.String("url", "http://localhost:6333", "Qdrant's base URL")
	name := fs.String("collection", "", "collection")
	build := fs.String("build", "", "build directory of cmd/build: the document ID of each point")
	data := fs.String("data", "", "BEIR dataset directory of the test queries")
	queryVecs := fs.String("queries", "", "query vectors, a faiss flat index directory")
	sparseDir := fs.String("sparse", "", "output directory of cmd/sparse: the queries' sparse vectors")
	mode := fs.String("mode", "dense", "dense, sparse or hybrid")
	code := fs.String("code", "float32", "the collection's code: float32, int8 or binary")
	ef := fs.Int("ef", 0, "hnsw_ef")
	exact := fs.Bool("exact", false, "exact dense search, quantization ignored")
	k := fs.Int("k", 10, "hits per query")
	bm25Depth := fs.Int("bm25-depth", 0, "hits of the sparse prefetch of a hybrid search")
	denseDepth := fs.Int("dense-depth", 0, "hits of the dense prefetch of a hybrid search")
	out := fs.String("run", "", "output run file")
	tag := fs.String("tag", "qdrant", "run tag")
	fs.Parse(args) //nolint:errcheck // ExitOnError
	if *name == "" || *build == "" || *data == "" || *out == "" {
		return fmt.Errorf("run needs -collection, -build, -data and -run")
	}
	if *mode != "sparse" && *queryVecs == "" || *mode != "dense" && *sparseDir == "" {
		return fmt.Errorf("mode %s needs -queries for a dense search and -sparse for a sparse one", *mode)
	}
	if *mode != "sparse" && !*exact && *ef <= 0 {
		return fmt.Errorf("an HNSW search needs -ef")
	}
	ids, err := store.ReadIDs(*build)
	if err != nil {
		return err
	}
	queries, err := beir.TestQueries(*data)
	if err != nil {
		return err
	}
	vecs := map[string][]float32{}
	if *queryVecs != "" {
		qids, qv, dim, err := dense.ReadFaissFlat(*queryVecs)
		if err != nil {
			return err
		}
		for i, q := range qids {
			vecs[q] = qv[i*dim : (i+1)*dim]
		}
	}
	sparses := map[string]sparse.Vector{}
	if *sparseDir != "" {
		if sparses, err = readSparseQueries(filepath.Join(*sparseDir, "queries.jsonl")); err != nil {
			return err
		}
	}
	c := client(*url)
	points := qdrant.Points(ids)
	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	for _, q := range slices.Sorted(maps.Keys(queries)) {
		s := qdrant.Search{Vector: vecs[q], Sparse: sparses[q], K: *k, Mode: *mode, BM25Depth: *bm25Depth, DenseDepth: *denseDepth, EF: *ef, Exact: *exact, Code: qdrant.Code(*code)}
		if *mode != "sparse" && s.Vector == nil {
			f.Close() //nolint:errcheck // the missing vector is the error to report
			return fmt.Errorf("query %s has no vector", q)
		}
		hs, err := c.Query(context.Background(), *name, s)
		if err != nil {
			f.Close() //nolint:errcheck // the query error is the one to report
			return fmt.Errorf("query %s: %w", q, err)
		}
		hits, err := points.Hits(hs)
		if err != nil {
			f.Close() //nolint:errcheck // the mapping error is the one to report
			return fmt.Errorf("query %s: %w", q, err)
		}
		for i, h := range hits {
			if _, err := fmt.Fprintf(w, "%s Q0 %s %d %s %s\n", q, h.DocID, i+1, strconv.FormatFloat(h.Score, 'g', -1, 32), *tag); err != nil {
				f.Close() //nolint:errcheck // the write error is the one to report
				return err
			}
		}
	}
	if err := w.Flush(); err != nil {
		f.Close() //nolint:errcheck // the write error is the one to report
		return err
	}
	return f.Close()
}

func readSparseQueries(path string) (map[string]sparse.Vector, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only
	out := map[string]sparse.Vector{}
	dec := json.NewDecoder(f)
	for dec.More() {
		var q struct {
			ID string `json:"id"`
			sparse.Vector
		}
		if err := dec.Decode(&q); err != nil {
			return nil, err
		}
		out[q.ID] = q.Vector
	}
	return out, nil
}
