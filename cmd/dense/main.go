// Command dense writes the run for a BEIR dataset's test queries: each
// query vector is searched exactly against the document vectors that
// cmd/embed or encode/encode.py wrote, and the top 1000 per query go out in
// TREC format. The query vectors are read from -queries, as encode/encode.py
// writes them, or else each query, with the BGE instruction before it, is
// encoded with BGE-base-en-v1.5 on ONNX Runtime.
//
// With -ann it also builds an HNSW graph over the same vectors, with -m
// links and -efc efConstruction, inserting the documents in the order of
// build seed -seed (docs/PREREGISTRATION.md, Section 6), and writes, for each
// ef, the run of the same query vectors searched on the graph (D014), and
// prints the search times as JSON. -run may then be left out to skip the
// exact run.
//
// With -workers N the exact run searches N queries at a time; the run file
// is the same as with one.
//
// With -write-queries DIR it writes the query vectors it searches with to
// DIR, in the layout -queries reads, so that other builds can search the
// same vectors; without -run and -ann it then stops.
//
// Each run leaves out the hit whose document ID is the query's; -keep-self
// keeps it. Without -keep-self, a query whose own document the qrels judge
// relevant is an error (D074), and stderr says for how many queries the
// exact run left it out (D075).
package main

import (
	"bufio"
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

func main() {
	data := flag.String("data", "", "BEIR dataset directory")
	vectors := flag.String("vectors", "", "document vectors written by cmd/embed")
	model := flag.String("model", "", "directory holding bge-base-en-v1.5-optimized.onnx and tokenizer.json")
	ortLib := flag.String("ort", "", "path to libonnxruntime.so")
	out := flag.String("run", "", "output run file")
	k := flag.Int("k", 1000, "hits per query")
	ann := flag.String("ann", "", "also write the HNSW run for each ef to <ann>-ef<ef>.run")
	queryVecs := flag.String("queries", "", "test query vectors written by encode/encode.py, in place of encoding the queries with -model")
	tag := flag.String("tag", "bge-base-en-v1.5", "run tag")
	seed := flag.Uint64("seed", 0, "build seed of the graph: 0 inserts in corpus order")
	m := flag.Int("m", dense.GraphConfig.M, "links per node of the graph")
	efc := flag.Int("efc", dense.GraphConfig.EfConstruction, "efConstruction of the graph")
	grid := flag.String("grid", "m3", "ef values searched: m3, the eight of M3; study, the 65 of the study; or all, ef equal to the number of documents and -k hits, with -code int8 or binary")
	code := flag.String("code", "float32", "code of the graph search: float32, or int8 or binary rescored in float32 (D038)")
	workers := flag.Int("workers", 1, "queries of the exact run searched at a time")
	writeQueries := flag.String("write-queries", "", "also write the test query vectors to this directory, in the layout of -queries")
	keepSelf := flag.Bool("keep-self", false, "keep the query's own document in its hits")
	flag.Parse()
	g := graph{seed: *seed, m: *m, efc: *efc, efs: dense.EFs, workers: max(*workers, 1), keepSelf: *keepSelf}
	switch *grid {
	case "m3":
	case "study":
		g.efs, g.study = dense.StudyEFs, true
	case "all":
		g.all = true
	default:
		fmt.Fprintf(os.Stderr, "dense: unknown -grid %q\n", *grid)
		os.Exit(2)
	}
	var err error
	if g.code, err = dense.ParseCode(*code); err != nil {
		fmt.Fprintln(os.Stderr, "dense:", err)
		os.Exit(2)
	}
	if g.all && g.code == dense.Float32 {
		// The float32 graph search keeps the graph's top k by vec.Dot32, which
		// need not be the exact top k, and the run would carry the exact tag.
		fmt.Fprintln(os.Stderr, "dense: -grid all needs -code int8 or binary")
		os.Exit(2)
	}
	if err := run(*data, *vectors, *queryVecs, *writeQueries, *model, *ortLib, *out, *tag, *k, *ann, g, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "dense:", err)
		os.Exit(1)
	}
}

// graph is the build of the HNSW graph.
type graph struct {
	seed   uint64
	m, efc int
	efs    []int
	study  bool // the study's grid: runs cut as trec_eval ranks them
	all    bool // one ef, the number of documents, and runs k deep
	code   dense.Code
	// workers is the number of queries of the exact run searched at a time.
	workers int
	// keepSelf keeps each query's own document in the runs.
	keepSelf bool
}

// run writes the runs asked for; it says on log for how many queries the
// exact run left out their own document.
func run(data, vectors, queryVecs, queryOut, model, ortLib, out, tag string, k int, ann string, gr graph, log io.Writer) error {
	if out == "" && ann == "" && queryOut == "" {
		return errors.New("none of -run, -ann and -write-queries given")
	}
	qrels, err := beir.Qrels(data, "test")
	if err != nil {
		return err
	}
	if !gr.keepSelf && (out != "" || ann != "") {
		if err := eval.CheckSelf(qrels); err != nil {
			return err
		}
	}
	ids, vecs, dim, err := dense.ReadFaissFlat(vectors)
	if err != nil {
		return err
	}
	qids := slices.Sorted(maps.Keys(qrels))
	var byQID map[string][]float32
	if queryVecs != "" {
		byQID, err = readQueryVectors(queryVecs, qids, dim)
	} else {
		byQID, err = encodeQueries(data, qids, model, ortLib, dim)
	}
	if err != nil {
		return err
	}
	if queryOut != "" {
		if err := writeQueryVectors(queryOut, qids, byQID, dim); err != nil {
			return err
		}
	}
	x := &dense.Index{IDs: ids, Vecs: vecs}
	// RunQueries hands search each query's text; here the text is its ID.
	queries := make(map[string]string, len(qids))
	for _, qid := range qids {
		queries[qid] = qid
	}
	search := func(qid string, k int) ([]eval.Hit, error) {
		return x.Search(byQID[qid], k), nil
	}

	if out != "" {
		if gr.workers > 1 {
			hits := searchAll(x, byQID, qids, k, gr.workers)
			search = func(qid string, _ int) ([]eval.Hit, error) { return hits[qid], nil }
		}
		f, err := os.Create(out)
		if err != nil {
			return err
		}
		runQueries := eval.RunQueries
		if gr.keepSelf {
			runQueries = eval.RunQueriesKeepingSelf
		}
		w := bufio.NewWriter(f)
		left, err := runQueries(w, search, queries, k, tag)
		if err == nil {
			err = w.Flush()
		}
		if err = cmp.Or(err, f.Close()); err != nil {
			return err
		}
		if left > 0 {
			if _, err := fmt.Fprintf(log, "dense: left out of %d queries' hits the document whose ID is the query's; give -keep-self to keep it\n", left); err != nil {
				return err
			}
		}
	}
	if ann == "" {
		return nil
	}
	t, err := approximate(x, byQID, k, ann, tag, gr, out != "")
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(t)
}

// searchAll searches every query of qids exactly, workers at a time; each
// query's hits are those of x.Search alone.
func searchAll(x *dense.Index, qvecs map[string][]float32, qids []string, k, workers int) map[string][]eval.Hit {
	res := make([][]eval.Hit, len(qids))
	next := make(chan int)
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			for i := range next {
				res[i] = x.Search(qvecs[qids[i]], k)
			}
		})
	}
	for i := range qids {
		next <- i
	}
	close(next)
	wg.Wait()
	out := make(map[string][]eval.Hit, len(qids))
	for i, qid := range qids {
		out[qid] = res[i]
	}
	return out
}

type times struct {
	MeanMS   float64 `json:"mean_ms"`
	MedianMS float64 `json:"median_ms"`
}

type efTimes struct {
	EF int `json:"ef"`
	K  int `json:"k"`
	times
}

// approximate builds the graph of gr over x and writes one run per ef of
// gr.efs, dense.GraphDepth(ef) hits deep, the graph searched in gr.code. A
// query's own document is skipped inside the search, so each query gets
// that many lines. On the grid all, the one ef is the number of documents,
// the run is k deep and the query's own document is removed after the
// search, as in the exact run, whose tag the run takes: where every
// document is reachable from where the layer-0 search starts, an int8 or
// binary run then equals the exact run byte for byte (SPEC §7, criterion
// 3); the output says whether the graph is strongly connected on layer 0.
// The grid all is for int8 and binary only (main rejects float32). On the
// study's grid a run holds the top of all ef documents the search found, as
// cut cuts them; on M3's, for float32 the top of the graph's order, for int8
// and binary the top by score of the max(ef, depth) nodes the search found
// (D038). It returns the time
// per query on one goroutine of the graph search at each ef and, with
// timeExact, of exact search at depth k. On the study's grid that time
// includes scoring all ef documents, not GraphDepth(ef) as on M3's. With
// gr.keepSelf every run keeps the query's own document.
func approximate(x *dense.Index, qvecs map[string][]float32, k int, prefix, tag string, gr graph, timeExact bool) (any, error) {
	qids := slices.Sorted(maps.Keys(qvecs))
	start := time.Now()
	g, err := x.BuildGraph(gr.m, gr.efc, gr.seed)
	if err != nil {
		return nil, err
	}
	build := time.Since(start).Seconds()
	out := map[string]any{"build_seconds": build, "code": gr.code, "strongly_connected": g.StronglyConnected()}
	// BuildGraph arranges the rows in the build's order, so the codes come after it.
	var codes *dense.Codes
	if gr.code != dense.Float32 {
		if codes, err = dense.Encode(x.Vecs, len(x.Vecs)/len(x.IDs)); err != nil {
			return nil, err
		}
	}
	search := func(q []float32, k, ef int, skip string) []eval.Hit {
		if codes == nil {
			return x.SearchGraph(g, q, k, ef, skip)
		}
		return x.SearchCoded(g, codes, gr.code, q, k, ef, skip)
	}
	efs := gr.efs
	if gr.all {
		efs = []int{len(x.IDs)}
	}
	if timeExact {
		out["exact"] = timed(qids, func(qid string) { x.Search(qvecs[qid], k) })
	}
	var graph []efTimes
	for _, ef := range efs {
		depth := dense.GraphDepth(ef)
		if gr.all {
			depth = k
		}
		found := depth
		if gr.study {
			found = ef // every document of layer 0's search, ef >= k on the grid
		}
		hits := make(map[string][]eval.Hit, len(qids))
		t := timed(qids, func(qid string) {
			switch {
			case gr.keepSelf:
				hits[qid] = search(qvecs[qid], found, ef, "")
			case gr.all:
				// As the exact run: the query's own document removed after the search.
				hits[qid] = slices.DeleteFunc(search(qvecs[qid], found, ef, ""), func(h eval.Hit) bool { return h.DocID == qid })
			default:
				hits[qid] = search(qvecs[qid], found, ef, qid)
			}
		})
		if gr.study {
			for qid, h := range hits {
				hits[qid] = cut(h, depth)
			}
		}
		graph = append(graph, efTimes{ef, depth, t})
		runTag := fmt.Sprintf("%s-hnsw-ef%d", tag, ef)
		if gr.code != dense.Float32 {
			runTag = fmt.Sprintf("%s-hnsw-%s-ef%d", tag, gr.code, ef)
		}
		if gr.all {
			runTag = tag // the exact run's, so that the two files can be compared byte for byte
		}
		if err := writeRun(fmt.Sprintf("%s-ef%d.run", prefix, ef), qids, hits, runTag); err != nil {
			return nil, err
		}
	}
	out["hnsw"] = graph
	return out, nil
}

// cut returns the top k of hits as trec_eval ranks them in the run file:
// score as eval.WriteRun prints it, descending, ties by document ID
// descending (docs/PREREGISTRATION-AMENDMENTS.md, 15). Of documents tied at
// the cut that the search found, the run then keeps those that sort first
// in the exact run, not those of the lower node.
func cut(hits []eval.Hit, k int) []eval.Hit {
	r := make([]eval.Hit, len(hits))
	for i, h := range hits {
		r[i] = eval.Hit{DocID: h.DocID, Score: eval.Printed(h.Score)}
	}
	r = eval.Ranked(r)
	return r[:min(k, len(r))]
}

func timed(qids []string, search func(qid string)) times {
	d := make([]float64, len(qids))
	for i, qid := range qids {
		start := time.Now()
		search(qid)
		d[i] = float64(time.Since(start).Microseconds()) / 1000
	}
	var sum float64
	for _, v := range d {
		sum += v
	}
	slices.Sort(d)
	return times{MeanMS: sum / float64(len(d)), MedianMS: d[len(d)/2]}
}

func writeRun(path string, qids []string, hits map[string][]eval.Hit, tag string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	for _, qid := range qids {
		if err = eval.WriteRun(w, qid, hits[qid], tag); err != nil {
			break
		}
	}
	if err == nil {
		err = w.Flush()
	}
	return cmp.Or(err, f.Close())
}

// readQueryVectors reads the query vectors in dir, the layout of
// encode/encode.py, and returns those of qids, which must all be there and
// of dimension dim.
func readQueryVectors(dir string, qids []string, dim int) (map[string][]float32, error) {
	ids, vecs, d, err := dense.ReadFaissFlat(dir)
	if err != nil {
		return nil, err
	}
	if d != dim {
		return nil, fmt.Errorf("%s: query vectors of dimension %d, documents of %d", dir, d, dim)
	}
	all := make(map[string][]float32, len(ids))
	for i, id := range ids {
		all[id] = vecs[i*d : (i+1)*d]
	}
	out := make(map[string][]float32, len(qids))
	for _, qid := range qids {
		v, ok := all[qid]
		if !ok {
			return nil, fmt.Errorf("%s: no vector for test query %s", dir, qid)
		}
		out[qid] = v
	}
	return out, nil
}

// writeQueryVectors writes the vectors of qids, in that order, to dir in the
// layout readQueryVectors reads.
func writeQueryVectors(dir string, qids []string, byQID map[string][]float32, dim int) error {
	vecs := make([]float32, 0, len(qids)*dim)
	for _, qid := range qids {
		vecs = append(vecs, byQID[qid]...)
	}
	return dense.WriteFaissFlat(dir, qids, vecs, dim)
}

// encodeQueries encodes the test queries qids with BGE-base-en-v1.5 on
// ONNX Runtime, the instruction before each (D009).
func encodeQueries(data string, qids []string, model, ortLib string, dim int) (map[string][]float32, error) {
	if dim != dense.Dim {
		return nil, fmt.Errorf("document vectors of dimension %d, BGE-base-en-v1.5's are %d", dim, dense.Dim)
	}
	all, err := beir.Queries(data)
	if err != nil {
		return nil, err
	}
	texts := make([]string, len(qids))
	for i, qid := range qids {
		text, ok := all[qid]
		if !ok {
			return nil, fmt.Errorf("query %s is in the qrels but not in queries.jsonl", qid)
		}
		texts[i] = dense.QueryPrefix + text
	}
	if err := dense.Init(ortLib); err != nil {
		return nil, err
	}
	e, err := dense.NewEncoder(filepath.Join(model, "bge-base-en-v1.5-optimized.onnx"), filepath.Join(model, "tokenizer.json"), 512)
	if err != nil {
		return nil, err
	}
	defer e.Close() //nolint:errcheck // the vectors are copied out by then
	vecs, err := e.EncodeAll(texts, runtime.GOMAXPROCS(0), nil)
	if err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(qids))
	for i, qid := range qids {
		out[qid] = vecs[i*dim : (i+1)*dim]
	}
	return out, nil
}
