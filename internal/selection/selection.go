// Package selection selects a serving configuration as D021 does, timed as
// D045 times it, and reports its loss on half B; and it compares two
// configurations over blocks with D046's paired bootstrap.
//
// The selection sees half A alone. Rate projects every configuration onto
// A's queries, Finalists and Pick read only those ratings and A's times,
// and ReportB reads half B only for the configuration already selected.
package selection

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/sHyanorn/retrieval-lab/internal/serve"
	"github.com/sHyanorn/retrieval-lab/internal/study"
)

// Delta is D021's δ: a configuration has equal quality when its loss is at
// most Delta, compared as is, without rounding.
const Delta = 0.005

// Builds is the number of graphs a loss averages over, level seeds 1, 2
// and 3; build 1 is the build served.
const Builds = 3

// Split sorts the query IDs by the SHA-256 of their bytes and returns the
// first half, A, and the rest, B, each in that order. With an odd count B
// holds one more.
func Split(ids []string) (a, b []string) {
	type keyed struct {
		id  string
		sum [sha256.Size]byte
	}
	k := make([]keyed, len(ids))
	for i, id := range ids {
		k[i] = keyed{id, sha256.Sum256([]byte(id))}
	}
	slices.SortFunc(k, func(x, y keyed) int { return cmp.Or(bytes.Compare(x.sum[:], y.sum[:]), cmp.Compare(x.id, y.id)) })
	out := make([]string, len(k))
	for i := range k {
		out[i] = k[i].id
	}
	return out[:len(out)/2], out[len(out)/2:]
}

// Config is one configuration of SPEC §7's grid. In the dense tier the
// depths are 0; the encoder varies only end to end and is "float32"
// elsewhere.
type Config struct {
	Encoder    string // query encoder: float32 or int8
	Code       string // code of the graph search: float32, int8 or binary
	EF         int
	DenseDepth int
	BM25Depth  int
}

// Family is c without its ef: the combination of the other settings that
// contributes one finalist.
func (c Config) Family() Config { c.EF = 0; return c }

func (c Config) String() string {
	if c.DenseDepth == 0 && c.BM25Depth == 0 {
		return fmt.Sprintf("%s-%s-ef%d", c.Encoder, c.Code, c.EF)
	}
	return fmt.Sprintf("%s-%s-ef%d-d%d-b%d", c.Encoder, c.Code, c.EF, c.DenseDepth, c.BM25Depth)
}

// Point is a configuration's nDCG@10 per query on each build: NDCG[s] holds
// build s+1's.
type Point struct {
	Config
	NDCG [Builds]map[string]float64
}

// Reference is the exact pipeline's nDCG@10 per query.
type Reference map[string]float64

// Rating is a configuration's loss on one half.
type Rating struct {
	Config
	Loss float64
}

// score is the query's nDCG@10 averaged over the three builds, or build 1's.
func (p *Point) score(id string, build1 bool) (float64, error) {
	var sum float64
	for s := range Builds {
		v, ok := p.NDCG[s][id]
		if !ok {
			return 0, fmt.Errorf("%v: build %d has no nDCG@10 of query %s", p.Config, s+1, id)
		}
		if build1 {
			return v, nil
		}
		sum += v
	}
	return sum / Builds, nil
}

// loss is the mean over ids, summed in their order, of the reference's
// nDCG@10 less the point's, with the point's averaged over the builds or
// build 1's alone.
func loss(p *Point, ref Reference, ids []string, build1 bool) (float64, []float64, error) {
	if len(ids) == 0 {
		return 0, nil, errors.New("no queries")
	}
	diffs := make([]float64, len(ids))
	var total float64
	for i, id := range ids {
		r, ok := ref[id]
		if !ok {
			return 0, nil, fmt.Errorf("the reference has no nDCG@10 of query %s", id)
		}
		s, err := p.score(id, build1)
		if err != nil {
			return 0, nil, err
		}
		diffs[i] = r - s
		total += diffs[i]
	}
	return total / float64(len(ids)), diffs, nil
}

// Unique returns an error if two points share a configuration.
func Unique(points []Point) error {
	seen := make(map[Config]bool, len(points))
	for _, p := range points {
		if seen[p.Config] {
			return fmt.Errorf("duplicate point %v", p.Config)
		}
		seen[p.Config] = true
	}
	return nil
}

// Rate projects every point onto half A: its loss over the queries a. The
// ratings are all the selection reads of the points.
func Rate(points []Point, ref Reference, a []string) ([]Rating, error) {
	if err := Unique(points); err != nil {
		return nil, err
	}
	out := make([]Rating, len(points))
	for i := range points {
		l, _, err := loss(&points[i], ref, a, false)
		if err != nil {
			return nil, err
		}
		out[i] = Rating{points[i].Config, l}
	}
	return out, nil
}

// Finalists returns, for each family, its configuration of smallest ef
// whose loss on A is at most Delta, ordered by family; families with none
// contribute nothing.
func Finalists(ratings []Rating) []Rating {
	best := map[Config]Rating{}
	for _, r := range ratings {
		f := r.Family()
		if prev, ok := best[f]; r.Loss <= Delta && (!ok || r.EF < prev.EF) {
			best[f] = r
		}
	}
	out := make([]Rating, 0, len(best))
	for _, r := range best {
		out = append(out, r)
	}
	slices.SortFunc(out, func(x, y Rating) int { return compareConfig(x.Config, y.Config) })
	return out
}

func compareConfig(x, y Config) int {
	return cmp.Or(cmp.Compare(x.Encoder, y.Encoder), cmp.Compare(x.Code, y.Code), cmp.Compare(x.DenseDepth, y.DenseDepth),
		cmp.Compare(x.BM25Depth, y.BM25Depth), cmp.Compare(x.EF, y.EF))
}

// Stage picks the part of a query's time that a ranking uses.
type Stage func(serve.TimeRecord) int64

// Total is the request's whole time in process.
func Total(r serve.TimeRecord) int64 { return r.Total }

// BM25, Dense and Fuse are the stages that D045 ranks by within one query
// encoder.
func BM25(r serve.TimeRecord) int64  { return r.BM25 }
func Dense(r serve.TimeRecord) int64 { return r.Dense }
func Fuse(r serve.TimeRecord) int64  { return r.Fuse }

// Searches is D045's time within one query encoder: the sum of the medians
// of the BM25, HNSW and fusion stages, each from Median, the encoder's
// stage left out.
func Searches(recs []serve.TimeRecord, a []string) (int64, error) {
	var sum int64
	for _, st := range []Stage{BM25, Dense, Fuse} {
		m, err := Median(recs, a, st)
		if err != nil {
			return 0, err
		}
		sum += m
	}
	return sum, nil
}

// Passes is the number of passes of cmd/serve -times: pass 0, the warm-up,
// and the four kept.
const Passes = 5

// Median is D045's time of one configuration from its records, in
// nanoseconds: for each of passes 1 to 4 the mean over the queries a of
// stage, and of those four means the median, the mean of the second and
// third, rounded to the nanosecond. Every pass must time each query of a
// exactly once and no other.
func Median(recs []serve.TimeRecord, a []string, stage Stage) (int64, error) {
	means, err := PassMeans(recs, a, stage)
	if err != nil {
		return 0, err
	}
	slices.Sort(means)
	return int64(math.Round((means[1] + means[2]) / 2)), nil
}

// PassMeans returns, for each of passes 1 to 4 in order, the mean over the
// queries a of stage, in nanoseconds, after the checks Median makes.
func PassMeans(recs []serve.TimeRecord, a []string, stage Stage) ([]float64, error) {
	want := make(map[string]bool, len(a))
	for _, id := range a {
		want[id] = true
	}
	var sums [Passes]int64
	var seen [Passes]map[string]bool
	for p := range seen {
		seen[p] = make(map[string]bool, len(a))
	}
	for _, r := range recs {
		switch {
		case r.Pass < 0 || r.Pass >= Passes:
			return nil, fmt.Errorf("pass %d, want 0 to %d", r.Pass, Passes-1)
		case !want[r.Query]:
			return nil, fmt.Errorf("pass %d times query %s, which is not in half A", r.Pass, r.Query)
		case seen[r.Pass][r.Query]:
			return nil, fmt.Errorf("pass %d times query %s twice", r.Pass, r.Query)
		}
		seen[r.Pass][r.Query] = true
		sums[r.Pass] += stage(r)
	}
	means := make([]float64, 0, Passes-1)
	for p := range Passes {
		if len(seen[p]) != len(a) {
			return nil, fmt.Errorf("pass %d times %d of half A's %d queries", p, len(seen[p]), len(a))
		}
		if p > 0 {
			means = append(means, float64(sums[p])/float64(len(a)))
		}
	}
	return means, nil
}

// Candidate is a finalist with its time on A and the bytes it serves: the
// files of its build that the process reads and, end to end, its query
// encoder's model file.
type Candidate struct {
	Rating
	Time  int64 // nanoseconds, from Median
	Bytes int64
}

// compare orders candidates as D045 does: time, then bytes, then ef, dense
// depth and BM25 depth, each lower first.
func compare(x, y Candidate) int {
	return cmp.Or(cmp.Compare(x.Time, y.Time), cmp.Compare(x.Bytes, y.Bytes), cmp.Compare(x.EF, y.EF),
		cmp.Compare(x.DenseDepth, y.DenseDepth), cmp.Compare(x.BM25Depth, y.BM25Depth))
}

// ErrNone is Pick's error when no configuration has equal quality on A.
var ErrNone = errors.New("no configuration reaches δ on half A")

// Pick returns the candidate first in D045's order. Two candidates equal in
// every key of that order are an error, since D045 has no rule for them.
func Pick(cands []Candidate) (Candidate, error) {
	if len(cands) == 0 {
		return Candidate{}, ErrNone
	}
	best, tied := cands[0], false
	for _, c := range cands[1:] {
		switch d := compare(c, best); {
		case d < 0:
			best, tied = c, false
		case d == 0:
			tied = true
		}
	}
	if tied {
		return Candidate{}, fmt.Errorf("%v ties another finalist in time, bytes, ef and depths", best.Config)
	}
	return best, nil
}

// EndToEnd is D045's selection end to end. within holds the finalists of
// both query encoders, timed by Searches; whole times a configuration from
// the query text, by Total, and gives the bytes it serves, its encoder's
// model file included. Each encoder's finalists are ranked within the
// encoder, and the winners are then ranked by whole.
func EndToEnd(within []Candidate, whole func(Config) (time, bytes int64, err error)) (Candidate, error) {
	byEncoder := map[string][]Candidate{}
	for _, c := range within {
		byEncoder[c.Encoder] = append(byEncoder[c.Encoder], c)
	}
	var winners []Candidate
	for _, enc := range slices.Sorted(func(yield func(string) bool) {
		for e := range byEncoder {
			if !yield(e) {
				return
			}
		}
	}) {
		w, err := Pick(byEncoder[enc])
		if err != nil {
			return Candidate{}, fmt.Errorf("encoder %s: %w", enc, err)
		}
		t, b, err := whole(w.Config)
		if err != nil {
			return Candidate{}, fmt.Errorf("%v: %w", w.Config, err)
		}
		w.Time, w.Bytes = t, b
		winners = append(winners, w)
	}
	return Pick(winners)
}

// Report is a selected configuration's loss on half B.
type Report struct {
	Config
	Queries   int
	Loss      float64 // averaged over the three builds
	Low, High float64 // 95% interval of the paired bootstrap of Loss
	Build1    float64 // build 1's loss alone
	Above     bool    // Loss above Delta: selected on A, not of equal quality on B
}

// ReportB reports p's loss on the queries b, in Split's order: the mean of
// the per-query differences between the reference and p's nDCG@10 averaged
// over the builds, its 95% interval from study.Bootstrap over those
// differences (study.Resamples samples, study.Seed), and build 1's loss.
func ReportB(p Point, ref Reference, b []string) (Report, error) {
	l, diffs, err := loss(&p, ref, b, false)
	if err != nil {
		return Report{}, err
	}
	l1, _, err := loss(&p, ref, b, true)
	if err != nil {
		return Report{}, err
	}
	paired := make([][]float64, len(diffs))
	for i, d := range diffs {
		paired[i] = []float64{d}
	}
	lo, hi := study.Interval95(study.Bootstrap(study.Strata{paired}, study.Resamples, func(m []float64) float64 { return m[0] }))
	return Report{p.Config, len(b), l, lo, hi, l1, l > Delta}, nil
}

// Find returns the point of configuration c, and an error if there is none
// or more than one.
func Find(points []Point, c Config) (*Point, error) {
	var found *Point
	for i := range points {
		if points[i].Config != c {
			continue
		}
		if found != nil {
			return nil, fmt.Errorf("duplicate point %v", c)
		}
		found = &points[i]
	}
	if found == nil {
		return nil, fmt.Errorf("missing point %v", c)
	}
	return found, nil
}

// MedianP99 is the p99 in process of one configuration from its records,
// in nanoseconds: for each of passes 1 to 4 the p99 over the queries a of
// stage by nearest rank (the ⌈0.99·n⌉-th of the n sorted times), and of
// those four the median, the mean of the second and third, rounded to the
// nanosecond. The records are checked as Median checks them.
func MedianP99(recs []serve.TimeRecord, a []string, stage Stage) (int64, error) {
	if _, err := Median(recs, a, stage); err != nil {
		return 0, err
	}
	var times [Passes][]int64
	for _, r := range recs {
		times[r.Pass] = append(times[r.Pass], stage(r))
	}
	p99s := make([]float64, 0, Passes-1)
	for p := 1; p < Passes; p++ {
		slices.Sort(times[p])
		n := len(times[p])
		p99s = append(p99s, float64(times[p][int(math.Ceil(0.99*float64(n)))-1]))
	}
	slices.Sort(p99s)
	return int64(math.Round((p99s[1] + p99s[2]) / 2)), nil
}
