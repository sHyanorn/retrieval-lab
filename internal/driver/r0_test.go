package driver

import (
	"math"
	"strings"
	"testing"
)

func TestCeiling(t *testing.T) {
	run := func(cpus int, rate, lag float64, sent int) HeadroomRun {
		return HeadroomRun{CPUs: cpus, Rate: rate, LagP99ms: lag, Requests: 1000, Sent: sent}
	}
	for name, tc := range map[string]struct {
		runs []HeadroomRun
		want float64
	}{
		// Out of order; 8,000 lags; 12,000 holds again but lies above it;
		// the runs on 4 vCPUs do not count.
		"lag": {[]HeadroomRun{run(8, 12000, 0.5, 1000), run(8, 1000, 0.3, 1000), run(8, 8000, 1.2, 1000),
			run(8, 4000, 0.9, 1000), run(4, 2000, 5, 1000), run(8, 2000, 1.0, 1000)}, 4000},
		// 990 of 1,000 sent holds; 989 does not.
		"sent":     {[]HeadroomRun{run(8, 1000, 0.1, 1000), run(8, 2000, 0.1, 990), run(8, 4000, 0.1, 989)}, 2000},
		"none":     {[]HeadroomRun{run(8, 1000, 1.01, 1000), run(8, 2000, 0.1, 1000)}, 0},
		"only 4":   {[]HeadroomRun{run(4, 1000, 0.1, 1000)}, 0},
		"all hold": {[]HeadroomRun{run(8, 1000, 0.1, 1000), run(8, 24000, 0.9, 1000)}, 24000},
	} {
		if got := Ceiling(tc.runs, 8); got != tc.want {
			t.Errorf("%s: ceiling %v, want %v", name, got, tc.want)
		}
	}
}

func TestR0Verdict(t *testing.T) {
	p := func(v ...float64) []*float64 {
		out := make([]*float64, len(v))
		for i := range v {
			out[i] = &v[i]
		}
		return out
	}
	good := [][]*float64{p(10, 11, 12), p(5, 4.1, 5.9), p(1, 1, 1)}
	if ok, failed := R0Verdict(true, good); !ok || len(failed) != 0 {
		t.Fatalf("a passing R0 failed: %v", failed)
	}
	for name, tc := range map[string]struct {
		steady bool
		p99s   [][]*float64
		want   string
	}{
		"unsteady":   {false, good, "reference runs"},
		"spread":     {true, [][]*float64{p(10, 11, 13.3), p(5, 5, 5), p(1, 1, 1)}, "rate 1: p99 13.300"},
		"below":      {true, [][]*float64{p(10, 10, 10), p(5, 3.9, 5), p(1, 1, 1)}, "rate 2: p99 3.900"},
		"infinite":   {true, [][]*float64{p(10, 10, 10), p(5, 5, 5), {p(1)[0], nil, p(1)[0]}}, "rate 3 has a run without a finite p99"},
		"inf value":  {true, [][]*float64{p(10, 10, math.Inf(1)), p(5, 5, 5), p(1, 1, 1)}, "rate 1 has a run without"},
		"two runs":   {true, [][]*float64{p(10, 10), p(5, 5, 5), p(1, 1, 1)}, "rate 1 has 2 runs"},
		"mean ruled": {true, [][]*float64{p(10, 10, 12.1), p(5, 5, 5), p(1, 1, 1)}, "rate 1"},
	} {
		ok, failed := R0Verdict(tc.steady, tc.p99s)
		if ok || !strings.Contains(strings.Join(failed, "; "), tc.want) {
			t.Errorf("%s: pass %v, failed %v, want %q", name, ok, failed, tc.want)
		}
	}
}
