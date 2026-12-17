// Command load drives cmd/serve with open-loop load as the serving protocol
// sets it (D026, D033; BENCHMARKS.md, Serving protocol, Load and Runs).
//
// A run opens -conns keep-alive connections, then sends the test queries of
// -data, in an order drawn from -order-seed and repeated, at Poisson
// arrivals of -rate per second drawn from -seed: -warmup uncounted, then a
// window of the longer of -min-window and the time -min-count requests
// take, at most -max-window. Latency runs from a request's due time; a
// request without a 200 within -timeout of it counts as infinitely slow.
// Each response's top 10 is compared with -expect, the in-process run of
// cmd/serve; a degraded response, which answers a hybrid search from one
// branch, counts as one whose top 10 differs (D067). It writes every request to OUT/records.tsv and the run's
// percentiles, by nearest rank, and the conditions that make it invalid to
// OUT/summary.json; with -server-pid also the server's major page faults
// in the window and its resident memory at the window's end.
//
// With -capacity it searches the rates for the highest that meets -slo,
// from -cest, none above -ceiling, each run in OUT/run-NNN and the outcome in
// OUT/capacity.json. With -check it sends every query once, in ID order,
// one at a time, and writes the run of the responses to -check.
//
// With -target qdrant the requests go to Qdrant in place of cmd/serve: POST
// /collections/C/points/query with internal/qdrant's request of -mode
// dense, sparse or hybrid for -k hits on collection -collection, at hnsw_ef
// -ef with the rescoring of -code, a hybrid's prefetches -bm25-depth and
// -dense-depth deep; its point IDs are the rows of the build directory
// -build, and the sparse query vectors come from cmd/sparse's directory
// -sparse. Its -expect is the run that -check writes, each query sent
// alone, in the same format.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/driver"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

func main() {
	var l load
	data := flag.String("data", "", "BEIR dataset directory of the test queries")
	vectors := flag.String("queries", "", "query vectors, a faiss flat index directory, sent with each query")
	expect := flag.String("expect", "", "the in-process run to compare each response's top 10 with")
	orderSeed := flag.Uint64("order-seed", 1, "seed of the order of the queries")
	out := flag.String("out", "", "output directory, which must not exist")
	rate := flag.Float64("rate", 0, "requests per second")
	seed := flag.Uint64("seed", 1, "seed of the arrivals")
	capacityOn := flag.Bool("capacity", false, "search for the capacity")
	cest := flag.Float64("cest", 0, "the estimate of the capacity the search starts from, requests per second")
	ceiling := flag.Float64("ceiling", 0, "the round's ceiling: no rate of the capacity search above it; 0 for none")
	slo := flag.Duration("slo", 100*time.Millisecond, "the p99 latency a run must stay within")
	check := flag.String("check", "", "send every query once and write the run to this file")
	tag := flag.String("tag", "serve", "run tag of -check")
	flag.StringVar(&l.url, "url", "http://localhost:8080", "the server's base URL")
	flag.StringVar(&l.mode, "mode", "hybrid", "mode of the requests: hybrid, dense or bm25")
	flag.IntVar(&l.k, "k", 10, "hits per request")
	flag.DurationVar(&l.warmup, "warmup", 20*time.Second, "warm-up at the run's rate, not counted")
	flag.DurationVar(&l.minWindow, "min-window", 60*time.Second, "shortest window")
	flag.DurationVar(&l.maxWindow, "max-window", 180*time.Second, "longest window")
	flag.IntVar(&l.minCount, "min-count", 10000, "requests the window holds, if it can within -max-window")
	flag.DurationVar(&l.timeout, "timeout", 2*time.Second, "time after its due time a request has to be answered")
	flag.IntVar(&l.conns, "conns", 512, "keep-alive connections opened before the warm-up and kept idle between requests")
	flag.IntVar(&l.serverPID, "server-pid", 0, "the server's process, whose page faults and memory are read")
	targetName := flag.String("target", "serve", "the server: serve (cmd/serve) or qdrant")
	var qo qdrantOptions
	flag.StringVar(&qo.collection, "collection", "", "-target qdrant: the collection")
	flag.StringVar(&qo.build, "build", "", "-target qdrant: build directory of cmd/build, the document ID of each point")
	flag.StringVar(&qo.sparse, "sparse", "", "-target qdrant: output directory of cmd/sparse, the queries' sparse vectors")
	flag.StringVar(&qo.code, "code", "float32", "-target qdrant: the collection's code, float32, int8 or binary")
	flag.IntVar(&qo.ef, "ef", 0, "-target qdrant: hnsw_ef")
	flag.IntVar(&qo.bm25Depth, "bm25-depth", 0, "-target qdrant: hits of a hybrid search's sparse prefetch")
	flag.IntVar(&qo.denseDepth, "dense-depth", 0, "-target qdrant: hits of a hybrid search's dense prefetch")
	flag.Parse()
	err := func() error {
		queries, err := beir.TestQueries(*data)
		if err != nil {
			return err
		}
		var vecs map[string][]float32
		if *vectors != "" {
			if vecs, err = readVectors(*vectors, queries); err != nil {
				return err
			}
		}
		switch *targetName {
		case "serve":
			l.target = serveTarget(l.k, l.mode)
		case "qdrant":
			if l.target, err = qdrantTarget(qo, l.k, l.mode); err != nil {
				return err
			}
			if *check != "" {
				return writeFile(*check, func(w io.Writer) error { return l.target.writeRun(w, l.url, queries, vecs, *tag) })
			}
		default:
			return fmt.Errorf("-target %q: want serve or qdrant", *targetName)
		}
		if *check != "" {
			c := serve.Client{URL: l.url, HTTP: http.DefaultClient}
			return writeFile(*check, func(w io.Writer) error {
				return serve.WriteRun(w, queries, vecs, l.mode, l.k, *tag, func(r serve.Request) ([]eval.Hit, error) {
					resp, err := c.Search(r)
					return resp.EvalHits(), err
				})
			})
		}
		if l.queries, err = ordered(queries, vecs, *orderSeed, l.target); err != nil {
			return err
		}
		if *expect != "" {
			// The top 10 of a dense search at k > ef depends on k, so the
			// run must come from cmd/serve -run with the same -k and
			// configuration.
			if l.k < 10 {
				return fmt.Errorf("-k %d: -expect compares the top 10, so -k must be at least 10", l.k)
			}
			if l.expect, err = readExpect(*expect); err != nil {
				return err
			}
		}
		if err := os.Mkdir(*out, 0o755); err != nil {
			return err
		}
		if *capacityOn {
			return l.searchCapacity(*out, *cest, *ceiling, *slo)
		}
		_, err = l.runTo(*out, *rate, *seed)
		return err
	}()
	if err != nil {
		fmt.Fprintln(os.Stderr, "load:", err)
		os.Exit(1)
	}
}

// ordered returns the queries in ID order shuffled with seed, each with its
// request to t encoded, so that a run spends no time on it.
func ordered(queries map[string]string, vecs map[string][]float32, seed uint64, t target) ([]query, error) {
	var qs []query
	for _, id := range slices.Sorted(maps.Keys(queries)) {
		body, err := t.body(id, queries[id], vecs[id])
		if err != nil {
			return nil, err
		}
		qs = append(qs, query{id, queries[id], vecs[id], body})
	}
	r := rand.New(rand.NewPCG(seed, 1))
	r.Shuffle(len(qs), func(i, j int) { qs[i], qs[j] = qs[j], qs[i] })
	return qs, nil
}

// newQuery returns the query with its request to cmd/serve for k hits in
// mode encoded.
func newQuery(id, text string, vec []float32, k int, mode string) (query, error) {
	body, err := serveTarget(k, mode).body(id, text, vec)
	return query{id, text, vec, body}, err
}

func readVectors(dir string, queries map[string]string) (map[string][]float32, error) {
	ids, vecs, dim, err := dense.ReadFaissFlat(dir)
	if err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(ids))
	for i, id := range ids {
		out[id] = vecs[i*dim : (i+1)*dim]
	}
	for qid := range queries {
		if out[qid] == nil {
			return nil, fmt.Errorf("%s holds no vector of query %s", dir, qid)
		}
	}
	return out, nil
}

// readExpect reads the first 10 lines of each query of a run file.
func readExpect(path string) (map[string][]eval.Hit, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only
	run, err := eval.ReadRun(f)
	if err != nil {
		return nil, err
	}
	for qid, hits := range run {
		run[qid] = hits[:min(10, len(hits))]
	}
	return run, nil
}

// runTo runs one run and writes its records and summary to dir.
func (l *load) runTo(dir string, rate float64, seed uint64) (summary, error) {
	if rate <= 0 {
		return summary{}, fmt.Errorf("rate %g, want a positive rate", rate)
	}
	s, recs, err := l.run(rate, seed)
	if err != nil {
		return s, err
	}
	err = writeFile(filepath.Join(dir, "records.tsv"), func(w io.Writer) error {
		if _, err := fmt.Fprintln(w, "query\tdue_ns\tlag_ns\tlatency_ns\tstatus\twindow\tmismatch"); err != nil {
			return err
		}
		for _, r := range recs {
			if _, err := fmt.Fprintf(w, "%s\t%d\t%d\t%d\t%d\t%t\t%t\n", r.query, r.due, r.lag, r.latency, r.status, r.inWindow, r.mismatch); err != nil {
				return err
			}
		}
		return nil
	})
	if err == nil {
		err = writeJSON(filepath.Join(dir, "summary.json"), s)
	}
	return s, err
}

// attempt is one run of the capacity search.
type attempt struct {
	Run   string  `json:"run"`
	Rate  float64 `json:"rate"`
	Rep   int     `json:"rep"`
	Valid bool    `json:"valid"`
	// Overloaded: more than 1% of the window's requests got a 503 or no
	// answer in time, so the run misses the SLO whatever its validity.
	Overloaded bool `json:"overloaded"`
	Meets      bool `json:"meets"`
}

// searchCapacity runs the capacity search, each run in dir/run-NNN, and
// writes the runs and the outcome to dir/capacity.json. An overloaded run
// misses the SLO and is not run again (D049).
func (l *load) searchCapacity(dir string, cest, ceiling float64, slo time.Duration) error {
	if cest <= 0 {
		return fmt.Errorf("-cest %g, want a positive estimate", cest)
	}
	var runs []attempt
	var failed error
	meets := func(rate float64, rep int) bool {
		for range 3 {
			if failed != nil {
				return false
			}
			name := fmt.Sprintf("run-%03d", len(runs)+1)
			d := filepath.Join(dir, name)
			if failed = os.Mkdir(d, 0o755); failed != nil {
				return false
			}
			s, err := l.runTo(d, rate, uint64(rep))
			if failed = err; err != nil {
				return false
			}
			a := attempt{Run: name, Rate: rate, Rep: rep, Valid: len(s.Invalid) == 0, Overloaded: s.Overloaded}
			a.Meets = a.Valid && !a.Overloaded && s.P99ms != nil && *s.P99ms <= float64(slo.Nanoseconds())/1e6
			runs = append(runs, a)
			if a.Valid || a.Overloaded {
				return a.Meets
			}
		}
		return false
	}
	c, reason, missed := driver.Capacity(cest, ceiling, meets)
	if failed != nil {
		return failed
	}
	return writeJSON(filepath.Join(dir, "capacity.json"), struct {
		Estimate float64   `json:"estimate"`
		Ceiling  float64   `json:"ceiling"` // 0: none
		SLOms    float64   `json:"slo_ms"`
		Capacity float64   `json:"capacity"`
		AtLeast  bool      `json:"at_least"` // the capacity is at least the ceiling
		Reason   string    `json:"reason,omitempty"`
		Missed   float64   `json:"missed_below,omitempty"` // the highest rate below the capacity that missed the SLO
		Runs     []attempt `json:"runs"`
	}{cest, ceiling, float64(slo.Nanoseconds()) / 1e6, c, reason == driver.AtLeastCeiling, reason, missed, runs})
}

func writeJSON(path string, v any) error {
	return writeFile(path, func(w io.Writer) error {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		return enc.Encode(v)
	})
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
