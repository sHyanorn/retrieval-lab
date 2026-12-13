// Command topcheck checks a comparator's exact search against this
// system's (D027, D060): for every query of the reference run, the
// comparator's first 10 documents (-depth) must be the reference's in the
// same order, except where two documents tie (internal/topcheck). It prints
// the counts and every query that is not equal as JSON, and exits with
// status 1 if any query differs.
//
// With -hybrid it checks a comparator's exact hybrid search in two parts
// (topcheck.Hybrid, D061): -got is its hybrid run, -sparse and -dense its two
// lists searched alone, -ref-sparse this system's exact sparse run
// (cmd/sparse's exact.run, BM25's scores as float32) and -ref-dense its exact
// dense run; -ulps applies to the sparse list only. It prints the
// three results and exits with status 1 if either part fails.
package main

import (
	"encoding/json"
	"flag"
	"log"
	"os"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/topcheck"
)

func main() {
	log.SetFlags(0)
	ref := flag.String("ref", "", "this system's exact run, deep enough to score the comparator's top 10")
	got := flag.String("got", "", "the comparator's exact run")
	ulps := flag.Int("ulps", 0, "float32 steps between the reference's scores within which a swap is excused; 0 for none")
	depth := flag.Int("depth", topcheck.K, "documents compared per query, without -hybrid")
	hybrid := flag.Bool("hybrid", false, "check a hybrid search in two parts")
	sparse := flag.String("sparse", "", "-hybrid: the comparator's sparse list, searched alone")
	dense := flag.String("dense", "", "-hybrid: the comparator's exact dense list, searched alone")
	refSparse := flag.String("ref-sparse", "", "-hybrid: this system's exact sparse run, deeper than -bm25-depth")
	refDense := flag.String("ref-dense", "", "-hybrid: this system's exact dense run, deeper than -dense-depth")
	bm25Depth := flag.Int("bm25-depth", 0, "-hybrid: the depth of the sparse list in the fusion")
	denseDepth := flag.Int("dense-depth", 0, "-hybrid: the depth of the dense list in the fusion")
	flag.Parse()
	if *hybrid {
		if *got == "" || *sparse == "" || *dense == "" || *refSparse == "" || *refDense == "" || *bm25Depth <= 0 || *denseDepth <= 0 {
			log.Fatal("usage: topcheck -hybrid -got RUN -sparse RUN -dense RUN -ref-sparse RUN -ref-dense RUN -bm25-depth N -dense-depth N [-ulps N]")
		}
		var runs [5]eval.Run
		for i, p := range []string{*got, *sparse, *dense, *refSparse, *refDense} {
			r, err := read(p)
			if err != nil {
				log.Fatal(err)
			}
			runs[i] = r
		}
		res := topcheck.Hybrid(runs[0], runs[1], runs[2], runs[3], runs[4], *bm25Depth, *denseDepth, *ulps)
		emit(res, res.Passed)
		return
	}
	if *ref == "" || *got == "" || *depth <= 0 {
		log.Fatal("usage: topcheck -ref RUN -got RUN [-ulps N] [-depth N]")
	}
	r, err := read(*ref)
	if err != nil {
		log.Fatal(err)
	}
	g, err := read(*got)
	if err != nil {
		log.Fatal(err)
	}
	res := topcheck.CheckDepth(r, g, *ulps, *depth)
	emit(res, res.Passed())
}

// emit prints v as JSON and exits with status 1 unless passed.
func emit(v any, passed bool) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		log.Fatal(err)
	}
	if !passed {
		os.Exit(1)
	}
}

// read reads a run, each query's hits in the order the file lists them.
func read(path string) (eval.Run, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only
	return eval.ReadRun(f)
}
