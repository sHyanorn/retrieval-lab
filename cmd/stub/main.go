// Command stub answers cmd/load at once, to measure the load generator
// alone (docs/BENCHMARKS.md, Serving protocol, Load): GET /healthz with 200
// and POST /search, whatever the body, after reading it, with the same
// response of -k hits, the size of cmd/serve's.
//
// With -write it writes, instead, -n synthetic test queries to DIR/data, a
// BEIR dataset directory, and their unit vectors of -dim values, drawn from
// a fixed seed, to DIR/vectors, a faiss flat index directory: the inputs of
// cmd/load's -data and -queries for a run against the stub.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

func main() {
	addr := flag.String("addr", "localhost:8080", "address to listen on")
	k := flag.Int("k", 10, "hits in each response")
	write := flag.String("write", "", "write synthetic queries and vectors to this directory, which must not exist, and exit")
	n := flag.Int("n", 3452, "queries of -write")
	dim := flag.Int("dim", 1024, "dimension of the vectors of -write")
	flag.Parse()
	if *write != "" {
		if err := writeQueries(*write, *n, *dim); err != nil {
			fmt.Fprintln(os.Stderr, "stub:", err)
			os.Exit(1)
		}
		return
	}
	body, err := response(*k)
	if err == nil {
		srv := &http.Server{Addr: *addr, Handler: handler(body), ReadHeaderTimeout: 10 * time.Second}
		err = srv.ListenAndServe()
	}
	fmt.Fprintln(os.Stderr, "stub:", err)
	os.Exit(1)
}

// response returns a response of k hits with IDs and scores as long as
// NQ's.
func response(k int) ([]byte, error) {
	var r serve.Response
	for i := range k {
		r.Hits = append(r.Hits, serve.Hit{ID: fmt.Sprintf("doc%d", 1000000+i), Score: 0.8123456789012345 - float64(i)/1000})
	}
	r.Stages.Dense = 1234.5
	return json.Marshal(r)
}

func handler(body []byte) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("POST /search", func(w http.ResponseWriter, req *http.Request) {
		if _, err := io.Copy(io.Discard, req.Body); err != nil {
			http.Error(w, "request body: "+err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write(body) //nolint:errcheck // the client sees a short response
	})
	return mux
}

// writeQueries writes n test queries of nine words and their unit vectors of
// dim values, from PCG(1, 2), to dir/data and dir/vectors.
func writeQueries(dir string, n, dim int) error {
	if n <= 0 || dim <= 0 {
		return fmt.Errorf("-n %d, -dim %d: want positive values", n, dim)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Join(dir, "data", "qrels"), 0o755); err != nil {
		return err
	}
	words := strings.Fields("who what when where how many the of in first last world war film song season episode president team")
	r := rand.New(rand.NewPCG(1, 2))
	var queries, qrels strings.Builder
	qrels.WriteString("query-id\tcorpus-id\tscore\n")
	ids := make([]string, n)
	vecs := make([]float32, 0, n*dim)
	for i := range n {
		ids[i] = fmt.Sprintf("q%d", i)
		text := make([]string, 9)
		for j := range text {
			text[j] = words[r.IntN(len(words))]
		}
		line, err := json.Marshal(map[string]string{"_id": ids[i], "text": strings.Join(text, " ")})
		if err != nil {
			return err
		}
		queries.Write(line)
		queries.WriteByte('\n')
		fmt.Fprintf(&qrels, "%s\tdoc\t1\n", ids[i])
		v := make([]float64, dim)
		var norm float64
		for j := range v {
			v[j] = r.NormFloat64()
			norm += v[j] * v[j]
		}
		for _, x := range v {
			vecs = append(vecs, float32(x/math.Sqrt(norm)))
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "data", "queries.jsonl"), []byte(queries.String()), 0o644); err != nil { //nolint:gosec // data, not secrets
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "data", "qrels", "test.tsv"), []byte(qrels.String()), 0o644); err != nil { //nolint:gosec // data, not secrets
		return err
	}
	return dense.WriteFaissFlat(filepath.Join(dir, "vectors"), ids, vecs, dim)
}
