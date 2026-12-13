package driver

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// HeadroomRates are the rates of the headroom measurement against cmd/stub
// (D048), in requests per second.
var HeadroomRates = []float64{1000, 2000, 4000, 8000, 12000, 16000, 20000, 24000}

// HeadroomRun is one run of cmd/load against cmd/stub, as headroom.json
// records it.
type HeadroomRun struct {
	CPUs     int     `json:"load_cpus"`
	Rate     float64 `json:"rate"`
	LagP99ms float64 `json:"lag_p99_ms"`
	Requests int     `json:"requests"` // due within the window
	Sent     int     `json:"sent_in_window"`
	Dir      string  `json:"dir"`
}

// Holds reports whether the run is valid by its send lag and its achieved
// rate: a lag p99 of at most 1 ms and at least 99% of the window's due
// requests sent within it.
func (h HeadroomRun) Holds() bool {
	return h.LagP99ms <= 1 && float64(h.Sent) >= 0.99*float64(h.Requests)
}

// Ceiling is the round's ceiling (D048, D051): the highest rate of the runs
// on the load generator's cpus vCPUs, 8 on a pod, up to which every such
// run holds, or 0 when the lowest does not.
func Ceiling(runs []HeadroomRun, cpus int) float64 {
	var on []HeadroomRun
	for _, h := range runs {
		if h.CPUs == cpus {
			on = append(on, h)
		}
	}
	slices.SortStableFunc(on, func(a, b HeadroomRun) int { return cmp.Compare(a.Rate, b.Rate) })
	ceiling := 0.0
	for _, h := range on {
		if !h.Holds() {
			break
		}
		ceiling = h.Rate
	}
	return ceiling
}

// R0Rates are R0's FiQA rates as factors of its C_est (D051).
var R0Rates = []float64{0.25, 0.5, 0.75}

// R0Spread is the most a run's p99 may lie from the median of its rate's
// three, as a share of that median (D049).
const R0Spread = 0.20

// R0Verdict judges R0 (D051): it passes when the probes' references are
// steady and, at each rate, each of the three runs' p99 lies within
// R0Spread of their median. A nil p99, an infinite one, fails. It returns
// the criteria that failed.
func R0Verdict(steady bool, p99s [][]*float64) (bool, []string) {
	failed := []string{}
	if !steady {
		failed = append(failed, "a probe's three reference runs are not within half its flag threshold of their median")
	}
	for i, runs := range p99s {
		if len(runs) != 3 {
			failed = append(failed, fmt.Sprintf("rate %d has %d runs, want 3", i+1, len(runs)))
			continue
		}
		v := make([]float64, 0, 3)
		for _, p := range runs {
			if p == nil || math.IsInf(*p, 0) || math.IsNaN(*p) {
				v = nil
				break
			}
			v = append(v, *p)
		}
		if v == nil {
			failed = append(failed, fmt.Sprintf("rate %d has a run without a finite p99", i+1))
			continue
		}
		med := slices.Sorted(slices.Values(v))[1]
		for _, x := range v {
			if math.Abs(x-med) > R0Spread*med {
				failed = append(failed, fmt.Sprintf("rate %d: p99 %.3f ms lies more than %.0f%% from the median %.3f ms of its three runs", i+1, x, 100*R0Spread, med))
				break
			}
		}
	}
	return len(failed) == 0, failed
}
