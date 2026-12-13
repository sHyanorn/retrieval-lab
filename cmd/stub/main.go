// Command stub answers cmd/load at once, to measure the load generator
// alone: GET /healthz with 200 and POST /search, whatever the body, after
// reading it, with the same response of -k hits, the size of cmd/serve's.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

func main() {
	addr := flag.String("addr", "localhost:8080", "address to listen on")
	k := flag.Int("k", 10, "hits in each response")
	flag.Parse()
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
