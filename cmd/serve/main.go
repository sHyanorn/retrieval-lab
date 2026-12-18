// Command serve serves one build directory of cmd/build with one model and
// one configuration (D022, D032): POST /search and GET /healthz on -addr,
// and, with -pprof, Go's profiles on a second address. ONNX Runtime, BM25
// and HNSW share as many slots as GOMAXPROCS.
//
// With -run, -times or -write-queries it serves nothing and runs the test
// queries of -data in process instead, in ID order, through the same
// searcher: -run writes their run in -mode for -k hits; -times runs every
// query -passes times, pass after pass, and writes each query's time and
// its stages' as JSON lines, pass 0 being the warm-up that the serving
// protocol discards, over half A or B of the queries with -half (D045
// times half A); -write-queries writes the serving encoder's query
// vectors in the layout -queries reads, and needs no -dir when it runs alone.
// With -queries every request carries its vector and skips the encoder.
// -code picks the code of the graph search and -encoder the query encoder,
// float32 or int8. -deadline bounds the wait of a hybrid search for its
// later branch (D070).
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/pprof"
	"os"
	"runtime"
	"slices"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

type options struct {
	dir, model, assets, ortLib string
	seed                       uint64
	cfg                        serve.Config
	code, encoder              string
	noEncoder                  bool
	addr, pprof                string

	data, mode, tag, queries string
	k, passes                int
	run, times, writeQueries string
	half                     string
}

func main() {
	var o options
	flag.StringVar(&o.dir, "dir", "", "build directory of cmd/build")
	flag.Uint64Var(&o.seed, "seed", 1, "level seed of the graph served")
	flag.StringVar(&o.model, "model", "", "Hugging Face name of the model, one of internal/dense's Models")
	flag.StringVar(&o.assets, "assets", "", "directory of the models, as scripts/dense.sh writes it")
	flag.StringVar(&o.ortLib, "ort", "", "path to libonnxruntime.so")
	flag.BoolVar(&o.noEncoder, "no-encoder", false, "load no encoder: every request carries its vector")
	flag.IntVar(&o.cfg.EF, "ef", serve.DefaultEF, "ef of the graph search")
	flag.IntVar(&o.cfg.DenseDepth, "dense-depth", serve.DefaultDenseDepth, "hits of the graph search that hybrid fuses")
	flag.IntVar(&o.cfg.BM25Depth, "bm25-depth", serve.DefaultBM25Depth, "hits of BM25 that hybrid fuses")
	flag.StringVar(&o.code, "code", serve.DefaultCode, "code of the graph search: float32, or int8 or binary rescored in float32")
	flag.DurationVar(&o.cfg.Deadline, "deadline", serve.DefaultDeadline, "how long a hybrid search waits for its later branch once the other has its hits, before it answers from the other alone; 0 waits without limit")
	flag.StringVar(&o.encoder, "encoder", serve.DefaultEncoder, "query encoder: float32, or int8 (D039); with -queries, the encoder of its vectors, as -times records it")
	flag.StringVar(&o.addr, "addr", "localhost:8080", "address to serve on")
	flag.StringVar(&o.pprof, "pprof", "", "address of the profiles; none if empty")
	flag.StringVar(&o.data, "data", "", "BEIR dataset directory of the test queries, in process")
	flag.StringVar(&o.mode, "mode", "hybrid", "mode of the queries in process: hybrid, dense or bm25")
	flag.IntVar(&o.k, "k", 10, "hits per query in process")
	flag.StringVar(&o.tag, "tag", "serve", "run tag")
	flag.StringVar(&o.queries, "queries", "", "query vectors, a faiss flat index directory, sent with each query in process")
	flag.StringVar(&o.run, "run", "", "write the run of the test queries to this file")
	flag.StringVar(&o.times, "times", "", "write the times of -passes passes over the test queries to this file")
	flag.IntVar(&o.passes, "passes", 5, "passes of -times")
	flag.StringVar(&o.half, "half", "", "time only half A or half B of the test queries with -times (D021); all of them if empty")
	flag.StringVar(&o.writeQueries, "write-queries", "", "write the encoder's test query vectors to this directory")
	flag.Parse()
	if err := run(o); err != nil {
		fmt.Fprintln(os.Stderr, "serve:", err)
		os.Exit(1)
	}
}

func run(o options) error {
	m, ok := dense.Models[o.model]
	if !ok {
		return fmt.Errorf("-model %q is not one of %v", o.model, slices.Sorted(maps.Keys(dense.Models)))
	}
	switch o.encoder {
	case "float32":
	case "int8":
		m = m.Int8()
	default:
		return fmt.Errorf("-encoder %q, want float32 or int8", o.encoder)
	}
	code, err := dense.ParseCode(o.code)
	if err != nil {
		return err
	}
	o.cfg.Code = code
	var enc serve.Encoder
	if !o.noEncoder {
		if err := dense.Init(o.ortLib); err != nil {
			return err
		}
		e, err := m.Open(o.assets)
		if err != nil {
			return err
		}
		defer e.Close() //nolint:errcheck // the process ends
		enc = func(q string) ([]float32, error) { return e.Encode(m.Query(q)) }
	}
	var queries map[string]string
	var qids []string
	if o.run != "" || o.times != "" || o.writeQueries != "" {
		if queries, err = beir.TestQueries(o.data); err != nil {
			return err
		}
		qids = slices.Sorted(maps.Keys(queries))
	}
	if o.writeQueries != "" {
		if enc == nil {
			return errors.New("-write-queries needs the encoder")
		}
		vecs := make([]float32, 0, len(qids)*m.Dim)
		for _, qid := range qids {
			v, err := enc(queries[qid])
			if err != nil {
				return fmt.Errorf("query %s: %w", qid, err)
			}
			vecs = append(vecs, v...)
		}
		if err := dense.WriteFaissFlat(o.writeQueries, qids, vecs, m.Dim); err != nil {
			return err
		}
		if o.dir == "" && o.run == "" && o.times == "" {
			return nil // the query vectors alone need no build directory
		}
	}
	st, err := store.Open(o.dir, o.model, m.Dim, o.seed, code)
	if err != nil {
		return err
	}
	defer st.Close() //nolint:errcheck // read-only
	s, err := serve.NewSearcher(st, enc, o.cfg, runtime.GOMAXPROCS(0))
	if err != nil {
		return err
	}
	if o.run == "" && o.times == "" && o.writeQueries == "" {
		return listen(o, s)
	}
	var vectors map[string][]float32
	if o.queries != "" {
		if vectors, err = readVectors(o.queries, qids); err != nil {
			return err
		}
	}
	if o.run != "" {
		search := func(r serve.Request) ([]eval.Hit, error) {
			hits, _, err := s.Search(context.Background(), r)
			return hits, err
		}
		if err := writeFile(o.run, func(w io.Writer) error { return serve.WriteRun(w, queries, vectors, o.mode, o.k, o.tag, search) }); err != nil {
			return err
		}
	}
	if o.times != "" {
		timed, err := half(qids, o.half)
		if err != nil {
			return err
		}
		return writeFile(o.times, func(w io.Writer) error { return passes(w, s, queries, timed, vectors, o) })
	}
	return nil
}

// readVectors reads the vectors of qids from a faiss flat directory.
func readVectors(dir string, qids []string) (map[string][]float32, error) {
	ids, vecs, dim, err := dense.ReadFaissFlat(dir)
	if err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(ids))
	for i, id := range ids {
		out[id] = vecs[i*dim : (i+1)*dim]
	}
	for _, qid := range qids {
		if out[qid] == nil {
			return nil, fmt.Errorf("%s holds no vector of query %s", dir, qid)
		}
	}
	return out, nil
}

// label names the configuration timed: with -no-encoder and -queries,
// -encoder must still name the encoder whose vectors -queries holds.
func label(o options) string {
	c := selection.Config{Encoder: o.encoder, Code: o.code, EF: o.cfg.EF, DenseDepth: o.cfg.DenseDepth, BM25Depth: o.cfg.BM25Depth}
	if o.mode == "dense" {
		c.DenseDepth, c.BM25Depth = 0, 0
	}
	return c.String()
}

// half returns the IDs of qids in half A or half B of selection.Split, in
// ID order, or all of them for "".
func half(qids []string, h string) ([]string, error) {
	a, b := selection.Split(qids)
	var keep []string
	switch h {
	case "":
		return qids, nil
	case "A":
		keep = a
	case "B":
		keep = b
	default:
		return nil, fmt.Errorf("-half %q, want A, B or empty", h)
	}
	return slices.Sorted(slices.Values(keep)), nil
}

func passes(w io.Writer, s *serve.Searcher, queries map[string]string, qids []string, vectors map[string][]float32, o options) error {
	enc := json.NewEncoder(w)
	for p := range o.passes {
		for _, qid := range qids {
			start := time.Now()
			_, st, err := s.Search(context.Background(), serve.Request{Query: queries[qid], Vector: vectors[qid], K: o.k, Mode: o.mode})
			total := time.Since(start)
			if err != nil {
				return fmt.Errorf("query %s: %w", qid, err)
			}
			r := serve.TimeRecord{Config: label(o), Seed: o.seed, Pass: p, Query: qid, Total: total.Nanoseconds(), Encode: st.Encode.Nanoseconds(), BM25: st.BM25.Nanoseconds(), Dense: st.Dense.Nanoseconds(), Fuse: st.Fuse.Nanoseconds(), Wait: st.Wait.Nanoseconds()}
			if err := enc.Encode(r); err != nil {
				return err
			}
		}
	}
	return nil
}

func writeFile(path string, write func(io.Writer) error) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	bw := bufio.NewWriter(f)
	err = write(bw)
	if err == nil {
		err = bw.Flush()
	}
	return errors.Join(err, f.Close())
}

func listen(o options, s *serve.Searcher) error {
	if o.pprof != "" {
		mux := http.NewServeMux()
		mux.HandleFunc("/debug/pprof/", pprof.Index)
		mux.HandleFunc("/debug/pprof/profile", pprof.Profile)
		mux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
		mux.HandleFunc("/debug/pprof/trace", pprof.Trace)
		go func() {
			fmt.Fprintln(os.Stderr, "serve: pprof:", http.ListenAndServe(o.pprof, mux)) //nolint:gosec // a local profiling port
		}()
	}
	fmt.Fprintf(os.Stderr, "serve: listening on %s\n", o.addr)
	srv := &http.Server{Addr: o.addr, Handler: serve.Handler(s), ReadHeaderTimeout: 10 * time.Second}
	return srv.ListenAndServe()
}
