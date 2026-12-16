package driver

import (
	"fmt"
	"math"
	"slices"
	"strings"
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
		got, reason, missed := Capacity(100, 0, threshold(c.t, c.failRate, c.failRep, &calls))
		if math.Abs(got-c.want) > 1e-9 || reason != c.reason || missed != 0 {
			t.Errorf("%s: capacity %g (%q, missed at %g), want %g (%q)", name, got, reason, missed, c.want, c.reason)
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
// search below it. A ceiling of 30, the only rate run, that misses in its
// three more runs gives no capacity, for that reason.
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
		"the only rate, the ceiling, misses in its three more runs": {ceiling: 30, t: 35, failRate: 30, failRep: 2,
			reason: "no rate at or below the highest that met the SLO met it in three more runs", calls: []call{
				{30, 1}, {30, 1}, {30, 2}, {30, 3},
			}},
	} {
		var calls []call
		got, reason, missed := Capacity(100, c.ceiling, threshold(c.t, c.failRate, c.failRep, &calls))
		if math.Abs(got-c.want) > 1e-9 || reason != c.reason || missed != 0 {
			t.Errorf("%s: capacity %g (%q, missed at %g), want %g (%q)", name, got, reason, missed, c.want, c.reason)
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

// TestCapacityMonotone: where latency rises with the rate, D062's search
// gives what D050's gave. Each profile meets the SLO in a single run up to
// a threshold and in the confirming runs up to it or 0.8 of it, with and
// without a ceiling. The lines were written by the search before D062:
// its capacity, its reason and every run, as rate/repetition; but for the
// reason of a ceiling that is the only rate run and misses in its three
// more runs, which named rates down to 0.05 times the estimate that never
// ran.
func TestCapacityMonotone(t *testing.T) {
	want := []string{
		"ceiling 0, single runs meet to 1, repetitions 2 and 3 to 1: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 0, single runs meet to 1, repetitions 2 and 3 to 0.8: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 0, single runs meet to 4, repetitions 2 and 3 to 4: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 0, single runs meet to 4, repetitions 2 and 3 to 3.2: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 0, single runs meet to 7, repetitions 2 and 3 to 7: 6.25 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3",
		"ceiling 0, single runs meet to 7, repetitions 2 and 3 to 5.6: 5 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3 5/1 5/2 5/3",
		"ceiling 0, single runs meet to 15, repetitions 2 and 3 to 15: 15 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3",
		"ceiling 0, single runs meet to 15, repetitions 2 and 3 to 12: 10 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3 10/1 10/2 10/3",
		"ceiling 0, single runs meet to 35, repetitions 2 and 3 to 35: 35 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 30/1 35/1 35/1 35/2 35/3",
		"ceiling 0, single runs meet to 35, repetitions 2 and 3 to 28: 20 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 30/1 35/1 35/1 35/2 35/3 30/1 30/2 30/3 20/1 20/2 20/3",
		"ceiling 0, single runs meet to 45, repetitions 2 and 3 to 45: 45 \"\"; 40/1 60/1 80/1 100/1 120/1 50/1 45/1 45/1 45/2 45/3",
		"ceiling 0, single runs meet to 45, repetitions 2 and 3 to 36: 0 \"no rate at or below the highest that met the SLO met it in three more runs\"; 40/1 60/1 80/1 100/1 120/1 50/1 45/1 45/1 45/2 45/3 40/1 40/2 40/3",
		"ceiling 0, single runs meet to 90, repetitions 2 and 3 to 90: 90 \"\"; 40/1 60/1 80/1 100/1 120/1 90/1 95/1 90/1 90/2 90/3",
		"ceiling 0, single runs meet to 90, repetitions 2 and 3 to 72: 60 \"\"; 40/1 60/1 80/1 100/1 120/1 90/1 95/1 90/1 90/2 90/3 80/1 80/2 80/3 60/1 60/2 60/3",
		"ceiling 0, single runs meet to 130, repetitions 2 and 3 to 130: 130 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 130/1 135/1 130/1 130/2 130/3",
		"ceiling 0, single runs meet to 130, repetitions 2 and 3 to 104: 100 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 130/1 135/1 130/1 130/2 130/3 120/1 120/2 120/3 100/1 100/2 100/3",
		"ceiling 0, single runs meet to 210, repetitions 2 and 3 to 210: 210 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 160/1 180/1 200/1 220/1 210/1 215/1 210/1 210/2 210/3",
		"ceiling 0, single runs meet to 210, repetitions 2 and 3 to 168: 160 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 160/1 180/1 200/1 220/1 210/1 215/1 210/1 210/2 210/3 200/1 200/2 200/3 180/1 180/2 180/3 160/1 160/2 160/3",
		"ceiling 0, single runs meet to 299, repetitions 2 and 3 to 299: 295 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 160/1 180/1 200/1 220/1 240/1 260/1 280/1 300/1 290/1 295/1 295/1 295/2 295/3",
		"ceiling 0, single runs meet to 299, repetitions 2 and 3 to 239.2: 220 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 160/1 180/1 200/1 220/1 240/1 260/1 280/1 300/1 290/1 295/1 295/1 295/2 295/3 290/1 290/2 290/3 280/1 280/2 280/3 260/1 260/2 260/3 240/1 240/2 240/3 220/1 220/2 220/3",
		"ceiling 0, single runs meet to 1e+09, repetitions 2 and 3 to 1e+09: 0 \"no rate up to 3 times the estimate misses the SLO\"; 40/1 60/1 80/1 100/1 120/1 140/1 160/1 180/1 200/1 220/1 240/1 260/1 280/1 300/1",
		"ceiling 0, single runs meet to 1e+09, repetitions 2 and 3 to 8e+08: 0 \"no rate up to 3 times the estimate misses the SLO\"; 40/1 60/1 80/1 100/1 120/1 140/1 160/1 180/1 200/1 220/1 240/1 260/1 280/1 300/1",
		"ceiling 30, single runs meet to 1, repetitions 2 and 3 to 1: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 30/1 20/1 10/1 5/1",
		"ceiling 30, single runs meet to 1, repetitions 2 and 3 to 0.8: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 30/1 20/1 10/1 5/1",
		"ceiling 30, single runs meet to 4, repetitions 2 and 3 to 4: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 30/1 20/1 10/1 5/1",
		"ceiling 30, single runs meet to 4, repetitions 2 and 3 to 3.2: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 30/1 20/1 10/1 5/1",
		"ceiling 30, single runs meet to 7, repetitions 2 and 3 to 7: 6.25 \"\"; 30/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3",
		"ceiling 30, single runs meet to 7, repetitions 2 and 3 to 5.6: 5 \"\"; 30/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3 5/1 5/2 5/3",
		"ceiling 30, single runs meet to 15, repetitions 2 and 3 to 15: 15 \"\"; 30/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3",
		"ceiling 30, single runs meet to 15, repetitions 2 and 3 to 12: 10 \"\"; 30/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3 10/1 10/2 10/3",
		"ceiling 30, single runs meet to 35, repetitions 2 and 3 to 35: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 35, repetitions 2 and 3 to 28: 0 \"no rate at or below the highest that met the SLO met it in three more runs\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 45, repetitions 2 and 3 to 45: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 45, repetitions 2 and 3 to 36: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 90, repetitions 2 and 3 to 90: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 90, repetitions 2 and 3 to 72: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 130, repetitions 2 and 3 to 130: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 130, repetitions 2 and 3 to 104: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 210, repetitions 2 and 3 to 210: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 210, repetitions 2 and 3 to 168: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 299, repetitions 2 and 3 to 299: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 299, repetitions 2 and 3 to 239.2: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 1e+09, repetitions 2 and 3 to 1e+09: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 30, single runs meet to 1e+09, repetitions 2 and 3 to 8e+08: 30 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 30/1 30/1 30/2 30/3",
		"ceiling 70, single runs meet to 1, repetitions 2 and 3 to 1: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 70/1 20/1 10/1 5/1",
		"ceiling 70, single runs meet to 1, repetitions 2 and 3 to 0.8: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 70/1 20/1 10/1 5/1",
		"ceiling 70, single runs meet to 4, repetitions 2 and 3 to 4: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 70/1 20/1 10/1 5/1",
		"ceiling 70, single runs meet to 4, repetitions 2 and 3 to 3.2: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 70/1 20/1 10/1 5/1",
		"ceiling 70, single runs meet to 7, repetitions 2 and 3 to 7: 6.25 \"\"; 40/1 60/1 70/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3",
		"ceiling 70, single runs meet to 7, repetitions 2 and 3 to 5.6: 5 \"\"; 40/1 60/1 70/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3 5/1 5/2 5/3",
		"ceiling 70, single runs meet to 15, repetitions 2 and 3 to 15: 15 \"\"; 40/1 60/1 70/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3",
		"ceiling 70, single runs meet to 15, repetitions 2 and 3 to 12: 10 \"\"; 40/1 60/1 70/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3 10/1 10/2 10/3",
		"ceiling 70, single runs meet to 35, repetitions 2 and 3 to 35: 35 \"\"; 40/1 60/1 70/1 20/1 30/1 35/1 35/1 35/2 35/3",
		"ceiling 70, single runs meet to 35, repetitions 2 and 3 to 28: 20 \"\"; 40/1 60/1 70/1 20/1 30/1 35/1 35/1 35/2 35/3 30/1 30/2 30/3 20/1 20/2 20/3",
		"ceiling 70, single runs meet to 45, repetitions 2 and 3 to 45: 45 \"\"; 40/1 60/1 70/1 50/1 45/1 45/1 45/2 45/3",
		"ceiling 70, single runs meet to 45, repetitions 2 and 3 to 36: 0 \"no rate at or below the highest that met the SLO met it in three more runs\"; 40/1 60/1 70/1 50/1 45/1 45/1 45/2 45/3 40/1 40/2 40/3",
		"ceiling 70, single runs meet to 90, repetitions 2 and 3 to 90: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 90, repetitions 2 and 3 to 72: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 130, repetitions 2 and 3 to 130: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 130, repetitions 2 and 3 to 104: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 210, repetitions 2 and 3 to 210: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 210, repetitions 2 and 3 to 168: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 299, repetitions 2 and 3 to 299: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 299, repetitions 2 and 3 to 239.2: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 1e+09, repetitions 2 and 3 to 1e+09: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 70, single runs meet to 1e+09, repetitions 2 and 3 to 8e+08: 70 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 70/1 70/1 70/2 70/3",
		"ceiling 150, single runs meet to 1, repetitions 2 and 3 to 1: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 150, single runs meet to 1, repetitions 2 and 3 to 0.8: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 150, single runs meet to 4, repetitions 2 and 3 to 4: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 150, single runs meet to 4, repetitions 2 and 3 to 3.2: 0 \"no rate down to 0.05 times the estimate meets the SLO\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1",
		"ceiling 150, single runs meet to 7, repetitions 2 and 3 to 7: 6.25 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3",
		"ceiling 150, single runs meet to 7, repetitions 2 and 3 to 5.6: 5 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 5/1 7.5/1 6.25/1 6.25/1 6.25/2 6.25/3 5/1 5/2 5/3",
		"ceiling 150, single runs meet to 15, repetitions 2 and 3 to 15: 15 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3",
		"ceiling 150, single runs meet to 15, repetitions 2 and 3 to 12: 10 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 10/1 15/1 17.5/1 15/1 15/2 15/3 10/1 10/2 10/3",
		"ceiling 150, single runs meet to 35, repetitions 2 and 3 to 35: 35 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 30/1 35/1 35/1 35/2 35/3",
		"ceiling 150, single runs meet to 35, repetitions 2 and 3 to 28: 20 \"\"; 40/1 60/1 80/1 100/1 120/1 20/1 30/1 35/1 35/1 35/2 35/3 30/1 30/2 30/3 20/1 20/2 20/3",
		"ceiling 150, single runs meet to 45, repetitions 2 and 3 to 45: 45 \"\"; 40/1 60/1 80/1 100/1 120/1 50/1 45/1 45/1 45/2 45/3",
		"ceiling 150, single runs meet to 45, repetitions 2 and 3 to 36: 0 \"no rate at or below the highest that met the SLO met it in three more runs\"; 40/1 60/1 80/1 100/1 120/1 50/1 45/1 45/1 45/2 45/3 40/1 40/2 40/3",
		"ceiling 150, single runs meet to 90, repetitions 2 and 3 to 90: 90 \"\"; 40/1 60/1 80/1 100/1 120/1 90/1 95/1 90/1 90/2 90/3",
		"ceiling 150, single runs meet to 90, repetitions 2 and 3 to 72: 60 \"\"; 40/1 60/1 80/1 100/1 120/1 90/1 95/1 90/1 90/2 90/3 80/1 80/2 80/3 60/1 60/2 60/3",
		"ceiling 150, single runs meet to 130, repetitions 2 and 3 to 130: 130 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 130/1 135/1 130/1 130/2 130/3",
		"ceiling 150, single runs meet to 130, repetitions 2 and 3 to 104: 100 \"\"; 40/1 60/1 80/1 100/1 120/1 140/1 130/1 135/1 130/1 130/2 130/3 120/1 120/2 120/3 100/1 100/2 100/3",
		"ceiling 150, single runs meet to 210, repetitions 2 and 3 to 210: 150 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 80/1 100/1 120/1 140/1 150/1 150/1 150/2 150/3",
		"ceiling 150, single runs meet to 210, repetitions 2 and 3 to 168: 150 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 80/1 100/1 120/1 140/1 150/1 150/1 150/2 150/3",
		"ceiling 150, single runs meet to 299, repetitions 2 and 3 to 299: 150 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 80/1 100/1 120/1 140/1 150/1 150/1 150/2 150/3",
		"ceiling 150, single runs meet to 299, repetitions 2 and 3 to 239.2: 150 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 80/1 100/1 120/1 140/1 150/1 150/1 150/2 150/3",
		"ceiling 150, single runs meet to 1e+09, repetitions 2 and 3 to 1e+09: 150 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 80/1 100/1 120/1 140/1 150/1 150/1 150/2 150/3",
		"ceiling 150, single runs meet to 1e+09, repetitions 2 and 3 to 8e+08: 150 \"every run at the ceiling met the SLO: the capacity is at least the ceiling\"; 40/1 60/1 80/1 100/1 120/1 140/1 150/1 150/1 150/2 150/3",
	}
	var got []string
	for _, ceiling := range []float64{0, 30, 70, 150} {
		for _, th := range []float64{1, 4, 7, 15, 35, 45, 90, 130, 210, 299, 1e9} {
			for _, t2f := range []float64{1, 0.8} {
				t2 := th * t2f
				var seq []string
				meets := func(r float64, rep int) bool {
					seq = append(seq, fmt.Sprintf("%.6g/%d", r, rep))
					if rep > 1 {
						return r <= t2
					}
					return r <= th
				}
				c, reason, missed := Capacity(100, ceiling, meets)
				got = append(got, fmt.Sprintf("ceiling %g, single runs meet to %g, repetitions 2 and 3 to %.6g: %.6g %q; %s", ceiling, th, t2, c, reason, strings.Join(seq, " ")))
				if missed != 0 {
					t.Errorf("%s: missed at %g", got[len(got)-1], missed)
				}
			}
		}
	}
	if len(got) != len(want) {
		t.Fatalf("%d profiles, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("got  %s\nwant %s", got[i], want[i])
		}
	}
}

// TestCapacityFalling: R0's shape (D062). The SLO is missed at 0.4 times
// the estimate, met from 0.6 up to 1.3 and missed above; the old search
// went down to 0.05 and gave no capacity. Now it does not go below 0.4,
// takes r1 above the lowest rate that met the SLO, confirms no rate below
// it, and gives the missed rate below the capacity.
func TestCapacityFalling(t *testing.T) {
	for name, c := range map[string]struct {
		ceiling, want, missed float64
		reason                string
		calls                 []call
	}{
		"no ceiling": {want: 130, missed: 40, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {130, 1}, {135, 1}, {130, 1}, {130, 2}, {130, 3},
		}},
		"ceiling": {ceiling: 110, want: 110, missed: 40, reason: AtLeastCeiling, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {110, 1}, {110, 1}, {110, 2}, {110, 3},
		}},
	} {
		var calls []call
		meets := func(r float64, rep int) bool {
			calls = append(calls, call{r, rep})
			return r >= 60-1e-9 && r <= 130+1e-9
		}
		got, reason, missed := Capacity(100, c.ceiling, meets)
		if math.Abs(got-c.want) > 1e-9 || reason != c.reason || math.Abs(missed-c.missed) > 1e-9 {
			t.Errorf("%s: capacity %g (%q), missed at %g; want %g (%q), %g", name, got, reason, missed, c.want, c.reason, c.missed)
		}
		if !slices.EqualFunc(calls, c.calls, func(a, b call) bool { return math.Abs(a.rate-b.rate) < 1e-9 && a.rep == b.rep }) {
			t.Errorf("%s: runs %v, want %v", name, calls, c.calls)
		}
	}
	// Confirming runs miss down to 0.8 times the estimate: the search
	// stops at the lowest rate that met the SLO, 60, and confirms nothing
	// below it.
	var calls []call
	got, reason, missed := Capacity(100, 0, func(r float64, rep int) bool {
		calls = append(calls, call{r, rep})
		return r >= 60-1e-9 && r <= 130+1e-9 && (rep == 1 || r < 70)
	})
	if got != 60 || reason != "" || missed != 40 {
		t.Errorf("confirming runs miss: capacity %g (%q), missed at %g; want 60, 40", got, reason, missed)
	}
	for _, c := range calls {
		if c.rep > 1 && c.rate < 60-1e-9 {
			t.Errorf("confirming run at %g, below the lowest rate that met the SLO", c.rate)
		}
	}
	// No rate meets the SLO in three runs: no capacity, and none below 60
	// confirmed.
	calls = nil
	got, reason, _ = Capacity(100, 0, func(r float64, rep int) bool {
		calls = append(calls, call{r, rep})
		return r >= 60-1e-9 && r <= 130+1e-9 && rep == 1
	})
	if got != 0 || reason != "no rate at or below the highest that met the SLO met it in three more runs" {
		t.Errorf("no confirmation: capacity %g (%q)", got, reason)
	}
	for _, c := range calls {
		if c.rate < 40-1e-9 || c.rep > 1 && c.rate < 60-1e-9 {
			t.Errorf("a run at %g, repetition %d", c.rate, c.rep)
		}
	}
	// Missed at 0.4, met from 0.6 up to 3 times the estimate: no capacity
	// found, for a reason that names the lowest rate that met the SLO.
	got, reason, _ = Capacity(100, 0, func(r float64, _ int) bool { return r >= 60-1e-9 })
	if got != 0 || reason != "no rate up to 3 times the estimate misses the SLO above the lowest that met it" {
		t.Errorf("no miss above: capacity %g (%q)", got, reason)
	}
	// Missed at 0.4, and a ceiling of 50 held by every higher rate: 50
	// met the SLO in one run and misses it in its three more runs.
	got, reason, _ = Capacity(100, 50, func(r float64, rep int) bool { return r >= 50-1e-9 && rep == 1 })
	if got != 0 || reason != "no rate at or below the highest that met the SLO met it in three more runs" {
		t.Errorf("at the ceiling: capacity %g (%q)", got, reason)
	}
	// Missed at 0.4 and 0.6, met from 0.8 to 1.3: the missed rate given is
	// the higher of the two, 60.
	got, _, missed = Capacity(100, 0, func(r float64, _ int) bool { return r >= 80-1e-9 && r <= 130+1e-9 })
	if got != 130 || missed != 60 {
		t.Errorf("two misses below: capacity %g, missed at %g; want 130, 60", got, missed)
	}
	// Missed at 0.4, met at 0.6 only, missed above, and met again at 1.0:
	// r1 is 0.8, the lowest miss above the lowest meet.
	calls = nil
	got, _, missed = Capacity(100, 0, func(r float64, rep int) bool {
		calls = append(calls, call{r, rep})
		return r >= 60-1e-9 && r <= 65+1e-9 || math.Abs(r-100) < 1e-9
	})
	if got != 65 || missed != 40 {
		t.Errorf("a second band: capacity %g, missed at %g; want 65, 40", got, missed)
	}
}
