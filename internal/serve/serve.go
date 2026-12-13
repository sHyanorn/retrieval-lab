// Package serve answers retrieval requests over one build directory, one
// model and one configuration (D022, D032), in process and over HTTP with
// JSON, through the same Searcher.
package serve

import (
	"encoding/json"
	"errors"
	"fmt"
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

// Config is a configuration of SPEC §7's grid that the dense and hybrid
// modes search with: ef, the depths that hybrid fuses, and the code the
// graph search runs on, which must be the store's.
type Config struct {
	EF, DenseDepth, BM25Depth int
	Code                      dense.Code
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
// holds its slot; a stage that did not run is 0.
type Stages struct {
	Encode, BM25, Dense, Fuse time.Duration
}

// ErrBusy is the error of a request that finds MaxWaiting requests waiting.
var ErrBusy = errors.New("serve: too many requests waiting")

// errBad marks an error of the request itself.
type errBad struct{ error }

func bad(format string, a ...any) error { return errBad{fmt.Errorf(format, a...)} }

// Search answers r: in hybrid mode BM25's top BM25Depth and the graph's top
// DenseDepth at EF fused by RRF; in dense mode the graph's top k at EF; in
// bm25 mode BM25's top k. Dense hits are scored and ordered as exact search
// scores them (D011). BM25 starts with the encoder, and the graph search
// follows the encoder; a request with a vector skips the encoder.
func (s *Searcher) Search(r Request) ([]eval.Hit, Stages, error) {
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
		hits, err := s.bm25(r.Query, r.K, &st.BM25)
		return hits, st, err
	case "dense":
		hits, err := s.dense(r, r.K, &st)
		return hits, st, err
	case "hybrid":
		type result struct {
			hits []eval.Hit
			err  error
		}
		lexical := make(chan result, 1)
		go func() {
			hits, err := s.bm25(r.Query, s.cfg.BM25Depth, &st.BM25)
			lexical <- result{hits, err}
		}()
		semantic, derr := s.dense(r, s.cfg.DenseDepth, &st)
		lr := <-lexical
		if err := errors.Join(lr.err, derr); err != nil {
			return nil, st, err
		}
		start := time.Now()
		fused := Fuse(lr.hits, semantic, s.cfg, r.K)
		st.Fuse = time.Since(start)
		return fused, st, nil
	}
	panic("serve: mode " + r.Mode + " passed the check above")
}

// run holds a slot while fn runs and records its time in d.
func (s *Searcher) run(d *time.Duration, fn func()) {
	s.slots <- struct{}{}
	start := time.Now()
	fn()
	*d = time.Since(start)
	<-s.slots
}

func (s *Searcher) bm25(query string, k int, d *time.Duration) (hits []eval.Hit, err error) {
	s.run(d, func() { hits, err = s.st.BM25.Search(query, k) })
	return hits, err
}

func (s *Searcher) dense(r Request, k int, st *Stages) (hits []eval.Hit, err error) {
	q := r.Vector
	if q == nil {
		s.run(&st.Encode, func() { q, err = s.enc(r.Query) })
		if err != nil {
			return nil, err
		}
	}
	s.run(&st.Dense, func() { hits = Dense(s.st, s.cfg, q, k) })
	return hits, nil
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
// value, so a client gets the in-process hits exactly.
type Response struct {
	Hits   []Hit `json:"hits"`
	Stages struct {
		Encode float64 `json:"encode"`
		BM25   float64 `json:"bm25"`
		Dense  float64 `json:"dense"`
		Fuse   float64 `json:"fuse"`
	} `json:"stages_us"`
}

// NewResponse is the response for hits and the stages' times.
func NewResponse(hits []eval.Hit, st Stages) Response {
	var resp Response
	resp.Hits = make([]Hit, len(hits))
	for i, h := range hits {
		resp.Hits[i] = Hit{h.DocID, h.Score}
	}
	us := func(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }
	resp.Stages.Encode, resp.Stages.BM25, resp.Stages.Dense, resp.Stages.Fuse = us(st.Encode), us(st.BM25), us(st.Dense), us(st.Fuse)
	return resp
}

// Handler serves POST /search and GET /healthz, which answers 200 once the
// handler exists, that is once the store is open.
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
		hits, st, err := s.Search(r)
		var b errBad
		switch {
		case errors.Is(err, ErrBusy):
			http.Error(w, err.Error(), http.StatusServiceUnavailable)
			return
		case errors.As(err, &b):
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		case err != nil:
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		body, err := json.Marshal(NewResponse(hits, st))
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write(body) //nolint:errcheck // a failed write is a client that has gone
	})
	return mux
}
