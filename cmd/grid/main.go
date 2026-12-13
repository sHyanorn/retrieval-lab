// Command grid computes the quality of SPEC §7's grid in process (D021) for
// one build directory of cmd/build and one query encoder's test query
// vectors. For each code and each graph it writes <out>/<encoder>-<code>-<seed>.tsv,
// as selection.WriteGrid writes it: the nDCG@10 per query of every
// configuration of the hybrid grid, every ef of the study at least the
// dense depth with dense depths 10, 100 and 1000 and BM25 depths 100 and
// 1000, and, for the float32 encoder, of the dense tier, the top 10 at each
// ef. It also writes <out>/reference.tsv, the exact dense run's and the
// exact hybrid's nDCG@10 per query, from the float32 serving encoder's
// vectors in -reference.
//
// Each configuration's hits are those that cmd/serve's searcher computes
// for it: the graph's top 10 in the dense tier; in the hybrid, the graph's
// top hits to the dense depth and BM25's to its depth, fused by
// serve.Fuse, keeping 1000 as the reference keeps them. BM25's hits are
// computed once per query and depth. nDCG@10 is trec_eval's on the run
// file the hits would print as: fusion ranks the hits in the order the
// searches return them, as it ranks a run file's lines, and scores that
// print alike tie.
package main

import (
	"errors"
	"flag"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

// The depths of SPEC §7's grid.
var (
	denseDepths = []int{10, 100, 1000}
	bm25Depths  = []int{100, 1000}
)

type options struct {
	dir, model, data, reference, queries, encoder, out string
	codes                                              []dense.Code
	seeds                                              []uint64
	efs                                                []int
	workers                                            int
}

func main() {
	var o options
	var codes, seeds, efs string
	flag.StringVar(&o.dir, "dir", "", "build directory of cmd/build")
	flag.StringVar(&o.model, "model", "", "Hugging Face name of the model, one of internal/dense's Models")
	flag.StringVar(&o.data, "data", "", "BEIR dataset directory of the test queries and qrels")
	flag.StringVar(&o.reference, "reference", "", "the float32 serving encoder's test query vectors, a faiss flat index directory")
	flag.StringVar(&o.queries, "queries", "", "the test query vectors searched, of the encoder -encoder; -reference if empty")
	flag.StringVar(&o.encoder, "encoder", "float32", "the query encoder of -queries: float32 or int8")
	flag.StringVar(&codes, "codes", "float32,int8,binary", "codes of the graph search")
	flag.StringVar(&seeds, "seeds", "1,2,3", "level seeds of the graphs")
	flag.StringVar(&efs, "efs", "study", "ef values: study, the 65 of the study, or a comma-separated list")
	flag.StringVar(&o.out, "out", "", "output directory")
	flag.IntVar(&o.workers, "workers", runtime.GOMAXPROCS(0), "queries searched at a time")
	flag.Parse()
	err := parseLists(&o, codes, seeds, efs)
	if err == nil {
		err = run(o)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "grid:", err)
		os.Exit(1)
	}
}

func parseLists(o *options, codes, seeds, efs string) error {
	for _, c := range strings.Split(codes, ",") {
		code, err := dense.ParseCode(c)
		if err != nil {
			return err
		}
		o.codes = append(o.codes, code)
	}
	for _, s := range strings.Split(seeds, ",") {
		v, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			return fmt.Errorf("-seeds: %w", err)
		}
		o.seeds = append(o.seeds, v)
	}
	if efs == "study" {
		o.efs = dense.StudyEFs
		return nil
	}
	for _, s := range strings.Split(efs, ",") {
		v, err := strconv.Atoi(s)
		if err != nil || v < 1 {
			return fmt.Errorf("-efs: %q", s)
		}
		o.efs = append(o.efs, v)
	}
	if !slices.IsSorted(o.efs) || len(slices.Compact(slices.Clone(o.efs))) != len(o.efs) {
		return errors.New("-efs: want ascending distinct values")
	}
	return nil
}

// configs lists the grid's configurations for code, in a fixed order.
func configs(encoder string, code dense.Code, efs []int) []selection.Config {
	var out []selection.Config
	for _, ef := range efs {
		if encoder == "float32" {
			out = append(out, selection.Config{Encoder: encoder, Code: string(code), EF: ef})
		}
		for _, dd := range denseDepths {
			if dd > ef {
				continue
			}
			for _, bd := range bm25Depths {
				out = append(out, selection.Config{Encoder: encoder, Code: string(code), EF: ef, DenseDepth: dd, BM25Depth: bd})
			}
		}
	}
	return out
}

func readVectors(dir string, qids []string) (map[string][]float32, int, error) {
	ids, vecs, dim, err := dense.ReadFaissFlat(dir)
	if err != nil {
		return nil, 0, err
	}
	out := make(map[string][]float32, len(ids))
	for i, id := range ids {
		out[id] = vecs[i*dim : (i+1)*dim]
	}
	for _, q := range qids {
		if out[q] == nil {
			return nil, 0, fmt.Errorf("%s holds no vector of query %s", dir, q)
		}
	}
	return out, dim, nil
}

// each runs fn for every index below n on workers goroutines.
func each(n, workers int, fn func(i int) error) error {
	var next atomic.Int64
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for {
				i := int(next.Add(1) - 1)
				if i >= n || errs[w] != nil {
					return
				}
				errs[w] = fn(i)
			}
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// ndcg is trec_eval's nDCG@10 of hits as a run file holds them: each score
// as eval.WriteRun prints it, so that scores that print alike tie and go
// by document ID descending.
func ndcg(judged map[string]int, hits []eval.Hit) float64 {
	printed := make([]eval.Hit, len(hits))
	for i, h := range hits {
		printed[i] = eval.Hit{DocID: h.DocID, Score: eval.Printed(h.Score)}
	}
	return eval.NDCG(judged, eval.Ranked(printed), 10)
}

func writeTo(path string, write func(*os.File) error) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(write(f), f.Close())
}

func run(o options) error {
	if o.workers < 1 {
		return fmt.Errorf("-workers %d, want at least 1", o.workers)
	}
	if o.encoder != "float32" && o.encoder != "int8" {
		return fmt.Errorf("-encoder %q, want float32 or int8", o.encoder)
	}
	if o.queries == "" {
		if o.encoder != "float32" {
			return errors.New("-queries: the int8 encoder's vectors are needed")
		}
		o.queries = o.reference
	}
	queries, err := beir.TestQueries(o.data)
	if err != nil {
		return err
	}
	qrels, err := beir.Qrels(o.data, "test")
	if err != nil {
		return err
	}
	qids := slices.Sorted(maps.Keys(queries))
	for _, q := range qids {
		if len(qrels[q]) == 0 {
			return fmt.Errorf("test query %s has no judgements", q)
		}
	}
	refVecs, dim, err := readVectors(o.reference, qids)
	if err != nil {
		return err
	}
	vecs, qdim, err := readVectors(o.queries, qids)
	if err != nil {
		return err
	}
	if qdim != dim {
		return fmt.Errorf("-queries has %d dimensions, -reference %d", qdim, dim)
	}
	if err := os.MkdirAll(o.out, 0o755); err != nil {
		return err
	}
	// BM25's hits and the exact dense run, from the first store opened.
	first, err := store.Open(o.dir, o.model, dim, o.seeds[0], dense.Float32)
	if err != nil {
		return err
	}
	start := time.Now()
	lexical := map[int][][]eval.Hit{}
	for _, bd := range bm25Depths {
		lexical[bd] = make([][]eval.Hit, len(qids))
	}
	denseRef, hybridRef := make([]float64, len(qids)), make([]float64, len(qids))
	err = each(len(qids), o.workers, func(i int) error {
		q := qids[i]
		for _, bd := range bm25Depths {
			hits, err := first.BM25.Search(queries[q], bd)
			if err != nil {
				return fmt.Errorf("query %s: %w", q, err)
			}
			lexical[bd][i] = hits
		}
		exact := first.Dense.Search(refVecs[q], serve.MaxK)
		denseRef[i] = ndcg(qrels[q], exact)
		all := serve.Config{DenseDepth: serve.MaxK, BM25Depth: serve.MaxK}
		hybridRef[i] = ndcg(qrels[q], serve.Fuse(lexical[serve.MaxK][i], exact, all, serve.MaxK))
		return nil
	})
	if err = errors.Join(err, first.Close()); err != nil {
		return err
	}
	dr, hr := selection.Reference{}, selection.Reference{}
	for i, q := range qids {
		dr[q], hr[q] = denseRef[i], hybridRef[i]
	}
	if err := writeTo(filepath.Join(o.out, "reference.tsv"), func(f *os.File) error { return selection.WriteReference(f, qids, dr, hr) }); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "grid: BM25 and the exact run of %d queries in %.0f s\n", len(qids), time.Since(start).Seconds())
	for _, code := range o.codes {
		cfgs := configs(o.encoder, code, o.efs)
		for _, seed := range o.seeds {
			start := time.Now()
			st, err := store.Open(o.dir, o.model, dim, seed, code)
			if err != nil {
				return err
			}
			values := make([][]float64, len(cfgs))
			for i := range values {
				values[i] = make([]float64, len(qids))
			}
			err = each(len(qids), o.workers, func(qi int) error {
				q := qids[qi]
				for ci := 0; ci < len(cfgs); {
					ef := cfgs[ci].EF
					semantic := map[int][]eval.Hit{}
					for ; ci < len(cfgs) && cfgs[ci].EF == ef; ci++ {
						c := cfgs[ci]
						k := max(c.DenseDepth, 10)
						if semantic[k] == nil {
							semantic[k] = serve.Dense(st, serve.Config{EF: ef, Code: code}, vecs[q], k)
						}
						if c.DenseDepth == 0 {
							values[ci][qi] = ndcg(qrels[q], semantic[k])
							continue
						}
						cfg := serve.Config{EF: ef, DenseDepth: c.DenseDepth, BM25Depth: c.BM25Depth, Code: code}
						values[ci][qi] = ndcg(qrels[q], serve.Fuse(lexical[c.BM25Depth][qi], semantic[k], cfg, serve.MaxK))
					}
				}
				return nil
			})
			if err = errors.Join(err, st.Close()); err != nil {
				return err
			}
			name := fmt.Sprintf("%s-%s-%d.tsv", o.encoder, code, seed)
			if err := writeTo(filepath.Join(o.out, name), func(f *os.File) error { return selection.WriteGrid(f, qids, cfgs, values) }); err != nil {
				return err
			}
			fmt.Fprintf(os.Stderr, "grid: %s, %d configurations, in %.0f s\n", name, len(cfgs), time.Since(start).Seconds())
		}
	}
	return nil
}
