// Command build writes the files that cmd/serve serves for one BEIR dataset
// and one model (D036): the BM25 index of the corpus, the document vectors
// and their IDs, and an HNSW graph for each level seed, built over the
// documents in corpus order on -workers inserting goroutines (BENCHMARKS.md,
// Serving protocol, Runs), and the SHA-256 of every file. The vectors are
// read from a faiss flat index directory, as cmd/embed and encode/encode.py
// write them, whose rows must be the corpus's documents in order. It prints
// each graph's build time and SHA-256 as JSON.
//
// A graph built on more than one goroutine can differ from build to build
// (D014), and so can Bleve's index files (D029): the SHA-256 record what was
// built, and R2 checks R1's files against them.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/sHyanorn/vecindex/hnsw"

	"github.com/sHyanorn/retrieval-lab/internal/store"
)

func main() {
	data := flag.String("data", "", "BEIR dataset directory")
	vectors := flag.String("vectors", "", "document vectors, a faiss flat index directory")
	out := flag.String("out", "", "output directory, which must not exist")
	seeds := flag.String("seeds", "1,2,3", "level seeds of the graphs, comma-separated")
	m := flag.Int("m", 16, "links per node of the graphs")
	efc := flag.Int("efc", 200, "efConstruction of the graphs")
	workers := flag.Int("workers", 8, "goroutines inserting nodes")
	flag.Parse()
	var ss []uint64
	for _, s := range strings.Split(*seeds, ",") {
		v, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "build: -seeds %q: %v\n", *seeds, err)
			os.Exit(2)
		}
		ss = append(ss, v)
	}
	res, err := store.Build(*data, *vectors, *out, ss, hnsw.Config{M: *m, EfConstruction: *efc, Workers: *workers})
	if err == nil {
		err = json.NewEncoder(os.Stdout).Encode(res)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "build:", err)
		os.Exit(1)
	}
}
