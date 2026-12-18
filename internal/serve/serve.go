// Package serve answers retrieval requests over one build directory, one
// model and one configuration (D022, D032), in process and over HTTP with
// JSON, through the same Searcher.
package serve

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/fusion"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

// MaxWaiting is how many requests beyond those holding a slot the server
// keeps; one more gets a 503 (D022).
const MaxWaiting = 1024

// MaxK is the most hits a request can ask for.
const MaxK = 1000

// rrfK is D015's constant.
const rrfK = 60

// Encoder embeds a query's text as the model's serving encoder does.
type Encoder func(query string) ([]float32, error)

// The defaults of cmd/serve's flags of a configuration, which cmd/drive
// also reads to name the configuration a plan serves.
const (
	DefaultEF         = 100
	DefaultDenseDepth = 100
	DefaultBM25Depth  = 1000
	DefaultCode       = "float32"
	DefaultEncoder    = "float32"
)

// DefaultDeadline is the default of cmd/serve's -deadline, cmd/load's
// -timeout, within which came every response of round R1 that cmd/load
// counted (D070).
const DefaultDeadline = 2 * time.Second

// Config is a configuration of SPEC §7's grid that the dense and hybrid
// modes search with: ef, the depths that hybrid fuses, and the code the
// graph search runs on, which must be the store's. Deadline is how long a
// hybrid search waits for one branch once the other has its hits; 0 waits
// without limit.
type Config struct {
	EF, DenseDepth, BM25Depth int
	Code                      dense.Code
	Deadline                  time.Duration
}

// Searcher runs requests on a store. ONNX Runtime calls, BM25 and HNSW
// each hold one of its slots while they run (D022).
type Searcher struct {
	st    *store.Store
	enc   Encoder // nil: requests must carry their vector
	dim   int
	cfg   Config
	slots chan struct{}
	held  atomic.Int64 // requests in the searcher
	wait  int          // MaxWaiting, lower in tests
}

// NewSearcher returns a searcher with the given number of slots; enc may be
// nil.
func NewSearcher(st *store.Store, enc Encoder, cfg Config, slots int) (*Searcher, error) {
	switch {
	case slots < 1:
		return nil, fmt.Errorf("%d slots, want at least 1", slots)
	case cfg.EF < cfg.DenseDepth || cfg.DenseDepth < 1 || cfg.BM25Depth < 1:
		return nil, fmt.Errorf("ef %d, dense depth %d, BM25 depth %d: want ef at least the dense depth and depths of at least 1", cfg.EF, cfg.DenseDepth, cfg.BM25Depth)
	case cfg.Code != st.Code:
		return nil, fmt.Errorf("code %q, but the store holds %q", cfg.Code, st.Code)
	}
	return &Searcher{st: st, enc: enc, dim: len(st.Dense.Vecs) / len(st.Dense.IDs), cfg: cfg, slots: make(chan struct{}, slots), wait: MaxWaiting}, nil
}

// Request is the body of POST /search.
type Request struct {
	Query  string    `json:"query"`
	Vector []float32 `json:"vector,omitempty"`
	K      int       `json:"k"`
	Mode   string    `json:"mode"` // hybrid, dense or bm25
}

// Stages are the times of a request's stages, each from the moment it
// holds its slot; a stage that did not run, or whose branch a hybrid
// search dropped at its deadline, is 0. Wait is the time the
// request's searches waited for their slots, summed over them, as BM25 and
// the dense branch of a hybrid request are each counted though they
// overlap, and leaves out a dropped branch's.
type Stages struct {
	Encode, BM25, Dense, Fuse, Wait time.Duration
}

// ErrBusy is the error of a request that finds MaxWaiting requests waiting.
var ErrBusy = errors.New("serve: too many requests waiting")

// errBad marks an error of the request itself.
type errBad struct{ error }

func bad(format string, a ...any) error { return errBad{fmt.Errorf(format, a...)} }

// BranchError is the error of a hybrid search one of whose branches failed
// or missed the deadline, which Search returns with the other branch's hits
// fused alone.
type BranchError struct {
	Branch string // bm25 or dense
	Err    error
}

func (e *BranchError) Error() string { return e.Branch + ": " + e.Err.Error() }

func (e *BranchError) Unwrap() error { return e.Err }

// Search answers r: in hybrid mode BM25's top BM25Depth and the graph's top
// DenseDepth at EF fused by RRF; in dense mode the graph's top k at EF; in
// bm25 mode BM25's top k. Dense hits are scored and ordered as exact search
// scores them (D011). BM25 starts with the encoder, and the graph search
// follows the encoder; a request with a vector skips the encoder. When one
// branch of a hybrid search fails, or has no hits within the deadline of the
// other's, Search returns the other's hits fused as a single list and a
// *BranchError; when both fail, an error alone. A dropped branch runs on
// until its search returns, holding its slot, and runs no further search. A
// request whose ctx is done while it waits for a slot leaves without
// running and returns ctx's error; a search already running runs to its end.
func (s *Searcher) Search(ctx context.Context, r Request) ([]eval.Hit, Stages, error) {
	var st Stages
	if r.Mode != "hybrid" && r.Mode != "dense" && r.Mode != "bm25" {
		return nil, st, bad("mode %q, want hybrid, dense or bm25", r.Mode)
	}
	if r.K < 1 || r.K > MaxK {
		return nil, st, bad("k %d, want 1 to %d", r.K, MaxK)
	}
	if r.Vector != nil && len(r.Vector) != s.dim {
		return nil, st, bad("vector of %d values, want %d", len(r.Vector), s.dim)
	}
	if r.Query == "" && (r.Mode != "dense" || r.Vector == nil) {
		return nil, st, bad("mode %q needs a query", r.Mode)
	}
	if r.Vector == nil && r.Mode != "bm25" && s.enc == nil {
		return nil, st, bad("no encoder: send the vector")
	}
	if n := s.held.Add(1); n > int64(cap(s.slots)+s.wait) {
		s.held.Add(-1)
		return nil, st, ErrBusy
	}
	defer s.held.Add(-1)
	switch r.Mode {
	case "bm25":
		hits, err := s.bm25(ctx, r.Query, r.K, &st.Wait, &st.BM25)
		return hits, st, err
	case "dense":
		hits, err := s.dense(ctx, r, r.K, &st)
		return hits, st, err
	case "hybrid":
		// A dropped branch that still waits for a slot leaves the queue
		// when Search returns.
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		lexical, semantic := make(chan branch, 1), make(chan branch, 1)
		go func() {
			var b branch
			b.hits, b.err = s.bm25(ctx, r.Query, s.cfg.BM25Depth, &b.st.Wait, &b.st.BM25)
			lexical <- b
		}()
		go func() {
			var b branch
			b.hits, b.err = s.dense(ctx, r, s.cfg.DenseDepth, &b.st)
			semantic <- b
		}()
		var lr, dr branch
		select {
		case lr = <-lexical:
			dr = s.other(lr, semantic)
		case dr = <-semantic:
			lr = s.other(dr, lexical)
		}
		st = Stages{Encode: dr.st.Encode, BM25: lr.st.BM25, Dense: dr.st.Dense, Wait: lr.st.Wait + dr.st.Wait}
		var failed error
		switch {
		case (lr.err != nil || dr.err != nil) && ctx.Err() != nil:
			return nil, st, ctx.Err()
		case lr.err != nil && dr.err != nil:
			return nil, st, errors.Join(lr.err, dr.err)
		case lr.err != nil:
			failed = &BranchError{"bm25", lr.err}
		case dr.err != nil:
			failed = &BranchError{"dense", dr.err}
		}
		start := time.Now()
		fused := Fuse(lr.hits, dr.hits, s.cfg, r.K)
		st.Fuse = time.Since(start)
		return fused, st, failed
	}
	panic("serve: mode " + r.Mode + " passed the check above")
}

// branch is the outcome of one branch of a hybrid search.
type branch struct {
	hits []eval.Hit
	st   Stages
	err  error
}

// other returns the branch c sends. When first has its hits and the
// searcher a deadline, it waits at most the deadline and then drops the
// branch: it returns one that failed, with no hits and no stages.
func (s *Searcher) other(first branch, c <-chan branch) branch {
	if first.err != nil || s.cfg.Deadline <= 0 {
		return <-c
	}
	t := time.NewTimer(s.cfg.Deadline)
	defer t.Stop()
	select {
	case b := <-c:
		return b
	case <-t.C:
		return branch{err: fmt.Errorf("no hits within %v of the other branch's", s.cfg.Deadline)}
	}
}

// run waits for a slot, adding the wait to wait, then holds it while fn
// runs, records fn's time in d and returns fn's error. When ctx is done
// before a slot is free, fn does not run and run returns ctx's error.
func (s *Searcher) run(ctx context.Context, wait, d *time.Duration, fn func() error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	start := time.Now()
	select {
	case s.slots <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	}
	*wait += time.Since(start)
	start = time.Now()
	err := fn()
	*d = time.Since(start)
	<-s.slots
	return err
}

func (s *Searcher) bm25(ctx context.Context, query string, k int, wait, d *time.Duration) (hits []eval.Hit, err error) {
	err = s.run(ctx, wait, d, func() (err error) {
		hits, err = s.st.BM25.Search(query, k)
		return err
	})
	return hits, err
}

func (s *Searcher) dense(ctx context.Context, r Request, k int, st *Stages) (hits []eval.Hit, err error) {
	q := r.Vector
	if q == nil {
		if err = s.run(ctx, &st.Wait, &st.Encode, func() (err error) {
			q, err = s.enc(r.Query)
			return err
		}); err != nil {
			return nil, err
		}
	}
	err = s.run(ctx, &st.Wait, &st.Dense, func() error {
		hits = Dense(s.st, s.cfg, q, k)
		return nil
	})
	return hits, err
}

// Dense is the graph search of Search: the top k of st's graph for the
// query vector q, at cfg's ef and with cfg's code.
func Dense(st *store.Store, cfg Config, q []float32, k int) []eval.Hit {
	if cfg.Code == dense.Float32 {
		return st.Dense.SearchGraph(st.Graph, q, k, cfg.EF, "")
	}
	return st.Dense.SearchCoded(st.Graph, st.Codes, cfg.Code, q, k, cfg.EF, "")
}

// Fuse is the fusion of hybrid Search: RRF of BM25's hits and the graph's
// to cfg's depths, keeping k.
func Fuse(lexical, semantic []eval.Hit, cfg Config, k int) []eval.Hit {
	return fusion.RRF([]eval.Run{{"": lexical}, {"": semantic}}, []int{cfg.BM25Depth, cfg.DenseDepth}, rrfK, k)[""]
}

// Hit is a hit in a response.
type Hit struct {
	ID    string  `json:"id"`
	Score float64 `json:"score"`
}

// Response is the body of a search's answer. Scores are float64, which
// encoding/json writes in the shortest form that reads back to the same
// value, so a client gets the in-process hits exactly. Degraded is set only
// when a branch of a hybrid search failed or missed the deadline: it names
// the branch and its error, and the hits are the other branch's alone.
type Response struct {
	Hits   []Hit `json:"hits"`
	Stages struct {
		Encode float64 `json:"encode"`
		BM25   float64 `json:"bm25"`
		Dense  float64 `json:"dense"`
		Fuse   float64 `json:"fuse"`
		Wait   float64 `json:"wait"`
	} `json:"stages_us"`
	Degraded string `json:"degraded,omitempty"`
}

// NewResponse is the response for hits and the stages' times.
func NewResponse(hits []eval.Hit, st Stages) Response {
	var resp Response
	resp.Hits = make([]Hit, len(hits))
	for i, h := range hits {
		resp.Hits[i] = Hit{h.DocID, h.Score}
	}
	us := func(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }
	resp.Stages.Encode, resp.Stages.BM25, resp.Stages.Dense, resp.Stages.Fuse, resp.Stages.Wait = us(st.Encode), us(st.BM25), us(st.Dense), us(st.Fuse), us(st.Wait)
	return resp
}

// Handler serves POST /search and GET /healthz, which answers 200 once the
// handler exists, that is once the store is open. A search runs under its
// request's context, so a request whose client has gone leaves the queue
// unanswered. A hybrid search one of whose branches failed or missed the
// deadline is answered with status 200, the other branch's hits and
// Degraded, and logged.
func Handler(s *Searcher) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("POST /search", func(w http.ResponseWriter, req *http.Request) {
		var r Request
		if err := json.NewDecoder(req.Body).Decode(&r); err != nil {
			http.Error(w, "request body: "+err.Error(), http.StatusBadRequest)
			return
		}
		hits, st, err := s.Search(req.Context(), r)
		var b errBad
		var branch *BranchError
		switch {
		case err != nil && req.Context().Err() != nil:
			return // the client has gone
		case errors.Is(err, ErrBusy):
			http.Error(w, err.Error(), http.StatusServiceUnavailable)
			return
		case errors.As(err, &b):
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		case errors.As(err, &branch):
			log.Printf("serve: hybrid search answered from one branch: %v", branch)
		case err != nil:
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		resp := NewResponse(hits, st)
		if branch != nil {
			resp.Degraded = branch.Error()
		}
		body, err := json.Marshal(resp)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write(body) //nolint:errcheck // a failed write is a client that has gone
	})
	return mux
}
