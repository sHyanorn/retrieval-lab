package selection

import (
	"errors"

	"github.com/sHyanorn/retrieval-lab/internal/study"
)

// MinBlocks is D046's least number of blocks a comparison needs.
const MinBlocks = 10

// Comparison is D046's comparison of two configurations over blocks.
type Comparison struct {
	Blocks    int
	Mean      float64 // mean over the blocks of the per-block difference x − y
	Low, High float64 // 95% interval of the paired bootstrap of Mean
	Resolved  bool    // at least MinBlocks blocks
	Differ    bool    // resolved, and the interval excludes 0
}

// CompareBlocks compares a figure of two configurations over the blocks
// left after void ones are dropped: x[i] and y[i] are the figures of block
// i. The interval is that of study.Bootstrap over the per-block
// differences, study.Resamples samples of the blocks with replacement from
// study.Seed, as ReportB's over queries. With fewer than MinBlocks blocks
// the comparison is not resolved and its interval is not computed.
func CompareBlocks(x, y []float64) (Comparison, error) {
	if len(x) != len(y) {
		return Comparison{}, errors.New("selection: one figure of each configuration per block")
	}
	if len(x) == 0 {
		return Comparison{}, errors.New("selection: no blocks")
	}
	paired := make([][]float64, len(x))
	var total float64
	for i := range x {
		d := x[i] - y[i]
		paired[i] = []float64{d}
		total += d
	}
	c := Comparison{Blocks: len(x), Mean: total / float64(len(x))}
	if len(x) < MinBlocks {
		return c, nil
	}
	c.Resolved = true
	c.Low, c.High = study.Interval95(study.Bootstrap(study.Strata{paired}, study.Resamples, func(m []float64) float64 { return m[0] }))
	c.Differ = c.Low > 0 || c.High < 0
	return c, nil
}
