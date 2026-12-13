// Command topcheck checks a comparator's exact search against this
// system's (D027, D060): for every query of the reference run, the
// comparator's first 10 documents must be the reference's in the same order,
// except where two documents tie (internal/topcheck). It prints the counts
// and every query that is not equal as JSON, and exits with status 1 if any
// query differs.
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
	flag.Parse()
	if *ref == "" || *got == "" {
		log.Fatal("usage: topcheck -ref RUN -got RUN [-ulps N]")
	}
	r, err := read(*ref)
	if err != nil {
		log.Fatal(err)
	}
	g, err := read(*got)
	if err != nil {
		log.Fatal(err)
	}
	res := topcheck.Check(r, g, *ulps)
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(res); err != nil {
		log.Fatal(err)
	}
	if !res.Passed() {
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
