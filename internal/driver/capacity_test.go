package driver

import (
	"math"
	"slices"
	"testing"
)

type call struct {
	rate float64
	rep  int
}

// threshold meets the SLO at rates up to t, but fails repetition rep of
// rate failRate.
func threshold(t, failRate float64, failRep int, calls *[]call) func(float64, int) bool {
	return func(r float64, rep int) bool {
		*calls = append(*calls, call{r, rep})
		if math.Abs(r-failRate) < 1e-9 && rep == failRep {
			return false
		}
		return r <= t+1e-9
	}
}

func TestCapacity(t *testing.T) {
	for name, c := range map[string]struct {
		t, failRate float64
		failRep     int
		want        float64
		reason      string
		calls       []call
	}{
		"between the first rates": {t: 90, want: 90, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {90, 1}, {95, 1}, {90, 1}, {90, 2}, {90, 3},
		}},
		"upward": {t: 210, want: 210, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {160, 1}, {180, 1}, {200, 1}, {220, 1},
			{210, 1}, {215, 1}, {210, 1}, {210, 2}, {210, 3},
		}},
		"downward": {t: 15, want: 15, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {20, 1}, {10, 1}, {15, 1}, {17.5, 1}, {15, 1}, {15, 2}, {15, 3},
		}},
		"a confirming run misses": {t: 90, failRate: 90, failRep: 2, want: 80, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {90, 1}, {95, 1}, {90, 1}, {90, 2}, {90, 3}, {80, 1}, {80, 2}, {80, 3},
		}},
		"no rate misses": {t: 1e9, reason: "no rate up to 3 times the estimate misses the SLO"},
		"no rate meets": {t: 1, reason: "no rate down to 0.05 times the estimate meets the SLO", calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {20, 1}, {10, 1}, {5, 1},
		}},
	} {
		var calls []call
		got, reason := Capacity(100, 0, threshold(c.t, c.failRate, c.failRep, &calls))
		if math.Abs(got-c.want) > 1e-9 || reason != c.reason {
			t.Errorf("%s: capacity %g (%q), want %g (%q)", name, got, reason, c.want, c.reason)
		}
		if c.calls != nil && !slices.EqualFunc(calls, c.calls, func(a, b call) bool { return math.Abs(a.rate-b.rate) < 1e-9 && a.rep == b.rep }) {
			t.Errorf("%s: runs %v, want %v", name, calls, c.calls)
		}
	}
	var calls []call
	Capacity(100, 0, threshold(1e9, 0, 0, &calls))
	if last := calls[len(calls)-1]; math.Abs(last.rate-300) > 1e-9 {
		t.Errorf("the upward search ends at %g, want 300", last.rate)
	}
}

// TestCapacityCeiling holds the search to a ceiling of 150 with an estimate
// of 100: no run goes above 150, a server that meets the SLO there has a
// capacity of at least 150, and one that misses it there gets the usual
// search below it.
func TestCapacityCeiling(t *testing.T) {
	for name, c := range map[string]struct {
		ceiling, t, failRate float64
		failRep              int
		want                 float64
		reason               string
		calls                []call
	}{
		"at least the ceiling": {ceiling: 150, t: 1e9, want: 150, reason: AtLeastCeiling, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {150, 1}, {150, 1}, {150, 2}, {150, 3},
		}},
		"a confirming run at the ceiling misses": {ceiling: 150, t: 1e9, failRate: 150, failRep: 3, want: 147.5, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {150, 1}, {150, 1}, {150, 2}, {150, 3},
			{145, 1}, {147.5, 1}, {147.5, 1}, {147.5, 2}, {147.5, 3},
		}},
		"below the ceiling": {ceiling: 150, t: 130, want: 130, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {130, 1}, {135, 1}, {130, 1}, {130, 2}, {130, 3},
		}},
		"ceiling among the first rates": {ceiling: 70, t: 1e9, want: 70, reason: AtLeastCeiling, calls: []call{
			{40, 1}, {60, 1}, {70, 1}, {70, 1}, {70, 2}, {70, 3},
		}},
		"ceiling above three times the estimate": {ceiling: 1000, t: 1e9, reason: "no rate up to 3 times the estimate misses the SLO"},
	} {
		var calls []call
		got, reason := Capacity(100, c.ceiling, threshold(c.t, c.failRate, c.failRep, &calls))
		if math.Abs(got-c.want) > 1e-9 || reason != c.reason {
			t.Errorf("%s: capacity %g (%q), want %g (%q)", name, got, reason, c.want, c.reason)
		}
		if c.calls != nil && !slices.EqualFunc(calls, c.calls, func(a, b call) bool { return math.Abs(a.rate-b.rate) < 1e-9 && a.rep == b.rep }) {
			t.Errorf("%s: runs %v, want %v", name, calls, c.calls)
		}
		for _, r := range calls {
			if r.rate > c.ceiling+1e-9 {
				t.Errorf("%s: a run at %g, above the ceiling %g", name, r.rate, c.ceiling)
			}
		}
	}
}
