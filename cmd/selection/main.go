// Command selection selects one model's configuration of one tier as D021 and
// D045 do, from the files of cmd/grid in -grid and the times of cmd/serve
// -times -half A in -times, and reports its loss on half B.
//
// -tier dense selects among the dense tier's configurations of -code, held
// to the exact dense run; -tier hybrid among the hybrid configurations of
// the float32 encoder, and -tier e2e among those of both encoders, held to
// the exact hybrid. Each family's finalist is its smallest ef whose loss on
// half A is at most δ. With -finalists, it writes the finalists to
// -out and stops: these are the configurations to time.
//
// Otherwise it reads each finalist's times from <times>/<config>.jsonl. In
// the hybrid tier the time is the request's whole time; end to end, within
// each encoder, the sum of the medians of the BM25, HNSW and fusion stages,
// and each encoder's winner is then timed whole from
// <times>/<config>.text.jsonl, timed from the query text, which
// it asks for by name once it knows the winners. Times with the vector
// given must have no encoding stage, and times from the text one; every
// record must name the finalist's configuration and graph 1. The dense tier has one family, so its finalist
// is selected without times. Ties go to the configuration serving fewer
// bytes (store.Bytes of build 1 and, end to end, the encoder's model file),
// then to the lower ef, dense depth and BM25 depth.
//
// It writes -out as JSON: the finalists, the selected configuration and
// its loss on half B with the 95% interval of the paired bootstrap, and
// build 1's loss on B.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/store"
	"github.com/sHyanorn/retrieval-lab/internal/study"
)

type options struct {
	grid, times, dir, model, assets, tier, code, out string
	finalistsOnly                                    bool
}

// Finalist is a finalist as -out records it.
type Finalist struct {
	Config string  `json:"config"`
	LossA  float64 `json:"loss_a"`
	TimeNS int64   `json:"time_ns,omitempty"`
	Bytes  int64   `json:"bytes,omitempty"`
}

// Result is the file -out.
type Result struct {
	Model     string     `json:"model"`
	Tier      string     `json:"tier"`
	Code      string     `json:"code,omitempty"`
	QueriesA  int        `json:"queries_a"`
	QueriesB  int        `json:"queries_b"`
	Finalists []Finalist `json:"finalists"`
	Selected  *Finalist  `json:"selected,omitempty"`
	WholeNS   int64      `json:"whole_ns,omitempty"` // end to end: the selected configuration's whole time on A
	B         *BReport   `json:"b,omitempty"`
	None      bool       `json:"none,omitempty"` // no configuration reaches δ on A
}

// BReport is the selected configuration's loss on half B.
type BReport struct {
	Loss   float64 `json:"loss"`
	Low    float64 `json:"low"`
	High   float64 `json:"high"`
	Build1 float64 `json:"build1"`
	Above  bool    `json:"above_delta"`
	Seed   uint64  `json:"seed"`
	Draws  int     `json:"draws"`
}

func main() {
	var o options
	flag.StringVar(&o.grid, "grid", "", "directory of cmd/grid's files, both encoders' for -tier e2e")
	flag.StringVar(&o.times, "times", "", "directory of the finalists' times")
	flag.StringVar(&o.dir, "dir", "", "build directory of cmd/build, for the bytes served")
	flag.StringVar(&o.model, "model", "", "Hugging Face name of the model")
	flag.StringVar(&o.assets, "assets", "", "directory of the models, for the encoders' model files (-tier e2e)")
	flag.StringVar(&o.tier, "tier", "", "dense, hybrid or e2e")
	flag.StringVar(&o.code, "code", "", "code of the dense tier")
	flag.StringVar(&o.out, "out", "", "output JSON file")
	flag.BoolVar(&o.finalistsOnly, "finalists", false, "write the finalists and stop")
	flag.Parse()
	if err := run(o); err != nil {
		fmt.Fprintln(os.Stderr, "selection:", err)
		os.Exit(1)
	}
}

func readGrid(path string) (map[selection.Config]map[string]float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only
	g, err := selection.ReadGrid(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return g, nil
}

// load reads the points of the tier from the grid files.
func load(o options) (qids []string, ref selection.Reference, points []selection.Point, err error) {
	f, err := os.Open(filepath.Join(o.grid, "reference.tsv"))
	if err != nil {
		return nil, nil, nil, err
	}
	qids, denseRef, hybridRef, err := selection.ReadReference(f)
	if err = errors.Join(err, f.Close()); err != nil {
		return nil, nil, nil, err
	}
	var encoders, codes []string
	var keep func(selection.Config) bool
	switch o.tier {
	case "dense":
		if _, err := dense.ParseCode(o.code); err != nil {
			return nil, nil, nil, err
		}
		encoders, codes, ref = []string{"float32"}, []string{o.code}, denseRef
		keep = func(c selection.Config) bool { return c.DenseDepth == 0 }
	case "hybrid", "e2e":
		encoders, codes, ref = []string{"float32"}, []string{"float32", "int8", "binary"}, hybridRef
		if o.tier == "e2e" {
			encoders = append(encoders, "int8")
		}
		keep = func(c selection.Config) bool { return c.DenseDepth > 0 }
	default:
		return nil, nil, nil, fmt.Errorf("-tier %q, want dense, hybrid or e2e", o.tier)
	}
	for _, enc := range encoders {
		for _, code := range codes {
			var grids [selection.Builds]map[selection.Config]map[string]float64
			for s := range grids {
				if grids[s], err = readGrid(filepath.Join(o.grid, fmt.Sprintf("%s-%s-%d.tsv", enc, code, s+1))); err != nil {
					return nil, nil, nil, err
				}
			}
			p, err := selection.Points(grids, keep)
			if err != nil {
				return nil, nil, nil, fmt.Errorf("%s-%s: %w", enc, code, err)
			}
			points = append(points, p...)
		}
	}
	if len(points) == 0 {
		return nil, nil, nil, fmt.Errorf("no configurations of tier %s in %s", o.tier, o.grid)
	}
	return qids, ref, points, nil
}

// median reads the times at path and returns time(records, a). Times from
// the query text must each have an encoder's stage and times with the
// vector given must have none.
func median(path string, c selection.Config, a []string, text bool, time func([]serve.TimeRecord, []string) (int64, error)) (int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close() //nolint:errcheck // read-only
	recs, err := serve.ReadTimes(f)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", path, err)
	}
	for _, r := range recs {
		if r.Config != c.String() || r.Seed != 1 {
			return 0, fmt.Errorf("%s: query %s of pass %d timed %s on graph %d, want %v on graph 1", path, r.Query, r.Pass, r.Config, r.Seed, c)
		}
		if (r.Encode > 0) != text {
			return 0, fmt.Errorf("%s: query %s of pass %d has an encoding time of %d ns, want it %s", path, r.Query, r.Pass, r.Encode, map[bool]string{true: "above 0, timed from the text", false: "0, the vector given"}[text])
		}
	}
	ns, err := time(recs, a)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", path, err)
	}
	return ns, nil
}

// bytesOf is the bytes c serves: build 1's files and, end to end, its
// encoder's model file.
func bytesOf(o options, c selection.Config) (int64, error) {
	n, err := store.Bytes(o.dir, 1, dense.Code(c.Code))
	if err != nil || o.tier != "e2e" {
		return n, err
	}
	m, ok := dense.Models[o.model]
	if !ok {
		return 0, fmt.Errorf("-model %q is not one of internal/dense's Models", o.model)
	}
	if c.Encoder == "int8" {
		m = m.Int8()
	}
	st, err := os.Stat(filepath.Join(o.assets, m.ONNX))
	if err != nil {
		return 0, err
	}
	return n + st.Size(), nil
}

func run(o options) error {
	qids, ref, points, err := load(o)
	if err != nil {
		return err
	}
	a, b := selection.Split(qids)
	ratings, err := selection.Rate(points, ref, a)
	if err != nil {
		return err
	}
	fin := selection.Finalists(ratings)
	res := Result{Model: o.model, Tier: o.tier, Code: o.code, QueriesA: len(a), QueriesB: len(b), Finalists: []Finalist{}}
	for _, r := range fin {
		res.Finalists = append(res.Finalists, Finalist{Config: r.Config.String(), LossA: r.Loss})
	}
	if o.finalistsOnly || len(fin) == 0 {
		res.None = len(fin) == 0
		return write(o.out, res)
	}
	// The selection: half A's ratings and times, nothing of B.
	cands := make([]selection.Candidate, len(fin))
	for i, r := range fin {
		cands[i].Rating = r
		if o.tier == "dense" {
			continue
		}
		timing := total
		if o.tier == "e2e" {
			timing = selection.Searches
		}
		if cands[i].Time, err = median(filepath.Join(o.times, r.Config.String()+".jsonl"), r.Config, a, false, timing); err != nil {
			return err
		}
		if cands[i].Bytes, err = bytesOf(o, r.Config); err != nil {
			return err
		}
		res.Finalists[i].TimeNS, res.Finalists[i].Bytes = cands[i].Time, cands[i].Bytes
	}
	var win selection.Candidate
	switch o.tier {
	case "dense":
		if len(cands) != 1 {
			return fmt.Errorf("the dense tier of code %s has %d finalists, want 1", o.code, len(cands))
		}
		win = cands[0]
	case "hybrid":
		win, err = selection.Pick(cands)
	case "e2e":
		win, err = selection.EndToEnd(cands, func(c selection.Config) (int64, int64, error) {
			ns, err := median(filepath.Join(o.times, c.String()+".text.jsonl"), c, a, true, total)
			if err != nil {
				return 0, 0, err
			}
			n, err := bytesOf(o, c)
			return ns, n, err
		})
	}
	if err != nil {
		return err
	}
	sel := Finalist{Config: win.Config.String(), LossA: win.Loss, Bytes: win.Bytes}
	if o.tier == "e2e" {
		res.WholeNS = win.Time
		for _, f := range res.Finalists {
			if f.Config == sel.Config {
				sel.TimeNS = f.TimeNS
			}
		}
	} else {
		sel.TimeNS = win.Time
	}
	res.Selected = &sel
	// Half B, for the configuration selected.
	p, err := selection.Find(points, win.Config)
	if err != nil {
		return err
	}
	rep, err := selection.ReportB(*p, ref, b)
	if err != nil {
		return err
	}
	res.B = &BReport{rep.Loss, rep.Low, rep.High, rep.Build1, rep.Above, studySeed, studyDraws}
	return write(o.out, res)
}

// total is the request's whole time, by Median.
func total(recs []serve.TimeRecord, a []string) (int64, error) {
	return selection.Median(recs, a, selection.Total)
}

func write(path string, res Result) error {
	b, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

// The bootstrap's seed and number of draws, recorded with the interval.
const (
	studySeed  = study.Seed
	studyDraws = study.Resamples
)
