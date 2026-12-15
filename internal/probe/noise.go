package probe

import (
	"errors"
	"slices"
	"time"
)

// The flag thresholds of Noise: the slowest of the server's vCPUs more than
// 10% slower than the reference, memory latency more than 15% above it,
// steal above 1% of the server vCPUs' time.
const (
	CPUThreshold    = 0.10
	MemoryThreshold = 0.15
	StealThreshold  = 0.01
)

// Slowest is the CPU probe's figure: the longest time of the vCPUs.
func Slowest(times []time.Duration) time.Duration { return slices.Max(times) }

// Reference is a probe's reference for the round: the median of a set of
// three runs, the last set the round takes (D062).
func Reference(first3 []float64) (float64, error) {
	if len(first3) != 3 {
		return 0, errors.New("probe: a reference takes three runs")
	}
	s := slices.Sorted(slices.Values(first3))
	return s[1], nil
}

// Flagged reports whether a probe's figure is more than threshold above
// its reference.
func Flagged(value, reference, threshold float64) bool { return value > reference*(1+threshold) }

// Steady is the test of a probe's set of three reference runs, R0's
// (D051) and each round's (D062): every run lies within half its flag
// threshold of their median.
func Steady(first3 []float64, threshold float64) (bool, error) {
	ref, err := Reference(first3)
	if err != nil {
		return false, err
	}
	for _, v := range first3 {
		if v > ref*(1+threshold/2) || v < ref*(1-threshold/2) {
			return false, nil
		}
	}
	return true, nil
}
