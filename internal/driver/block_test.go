package driver

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
	"time"
)

// blockFake serves A at 5 ms of CPU per response, B at 10 ms; Q, a
// comparator, takes A's C_est. Every p99 meets the SLO up to 900 per
// second.
func blockFake(t *testing.T) (*fake, *Driver, ServedBlock) {
	f := newFake(t)
	f.perResponse = 0.005
	f.p99 = func(r float64) float64 {
		if r <= 900 {
			return 5
		}
		return 20
	}
	d := newDriver(f)
	d.Blocks = true
	b := ServedBlock{Number: 2, Seed: 11, Out: t.TempDir(), VCPUs: 8,
		Configs: []BlockConfig{
			{Name: "A", CInProc: 8000, SLO: 10 * time.Millisecond, Groups: []string{"b"}},
			{Name: "B", CInProc: 4000, SLO: 10 * time.Millisecond, Groups: []string{"b", "h"}},
			{Name: "Q", CEstFrom: "A", SLO: 10 * time.Millisecond, Groups: []string{"b"}},
		},
		Use: func(n string) {
			f.cur = n
			if n == "B" {
				f.perResponse = 0.010
			} else {
				f.perResponse = 0.005
			}
		},
	}
	return f, d, b
}

// runs returns the trace's configurations with consecutive repeats
// collapsed, so that ABBA reads ABA.
func runs(trace []string) string {
	var out []string
	for _, c := range trace {
		if len(out) == 0 || out[len(out)-1] != c {
			out = append(out, c)
		}
	}
	return strings.Join(out, "")
}

// TestServedLater: a later block runs the calibrations of A and B first,
// in the drawn order, then each configuration's capacity search and its
// common runs, Q from A's C_est, at the plan's common rates with the
// block's number as the seed.
func TestServedLater(t *testing.T) {
	f, d, b := blockFake(t)
	b.Common = map[string][2]float64{"b": {100, 200}, "h": {50, 80}}
	outs, rates, err := d.Served(b)
	if err != nil {
		t.Fatal(err)
	}
	order := BlockOrder([]string{"A", "B", "Q"}, 11, 2)
	var got []string
	for _, o := range outs {
		got = append(got, o.Name)
	}
	if !slices.Equal(got, order) {
		t.Fatalf("outcomes in order %v, want %v", got, order)
	}
	// The first two runs are the two calibration runs, in the drawn order
	// without Q.
	cal := slices.DeleteFunc(slices.Clone(order), func(n string) bool { return n == "Q" })
	if !slices.Equal(f.trace[:2], cal) {
		t.Fatalf("first runs %v, want the calibrations %v", f.trace[:2], cal)
	}
	if want := strings.Join(cal, "") + strings.Join(order, ""); runs(f.trace) != want {
		t.Fatalf("runs %s, want %s", runs(f.trace), want)
	}
	byName := map[string]BlockOutcome{}
	for _, o := range outs {
		byName[o.Name] = o
	}
	if a, q := byName["A"], byName["Q"]; math.Abs(a.CEst-1600) > 1e-9 || q.CEst != a.CEst || q.Calibration != nil || byName["B"].CEst != 800 {
		t.Fatalf("C_est A %v, Q %v (calibration %v), B %v", a.CEst, q.CEst, q.Calibration, byName["B"].CEst)
	}
	if c := byName["B"].Common; len(c) != 4 || c[0].Rate != 100 || c[1].Rate != 200 || c[2].Group != "h" || c[3].Rate != 80 || !c[0].Meets {
		t.Fatalf("B's common runs %+v", c)
	}
	if rates["b"] != [2]float64{100, 200} {
		t.Fatalf("rates %v", rates)
	}
	for _, o := range outs {
		if o.Capacity <= 0 {
			t.Fatalf("%s: no capacity (%q)", o.Name, o.Reason)
		}
	}
}

// TestServedFirst: on the first block every capacity search runs before
// any common run; the common rates of group b come from this block's
// capacities, and h's from the plan.
func TestServedFirst(t *testing.T) {
	f, d, b := blockFake(t)
	b.First = true
	b.Common = map[string][2]float64{"h": {50, 80}}
	outs, rates, err := d.Served(b)
	if err != nil {
		t.Fatal(err)
	}
	var caps, cests []float64
	for _, n := range []string{"A", "B", "Q"} {
		for _, o := range outs {
			if o.Name == n {
				caps, cests = append(caps, o.Capacity), append(cests, o.CEst)
			}
		}
	}
	want, err := CommonRates(caps, cests)
	if err != nil {
		t.Fatal(err)
	}
	if rates["b"] != want || rates["h"] != [2]float64{50, 80} {
		t.Fatalf("rates %v, want b %v and h [50 80]", rates, want)
	}
	// The calibrations in the drawn order without Q, then every capacity
	// step in the drawn order, then every configuration's common runs in
	// that order: the last 8 runs (2 for A, 4 for B, 2 for Q), at the
	// common rates, seeded with the block's number.
	order := BlockOrder([]string{"A", "B", "Q"}, 11, 2)
	cal := slices.DeleteFunc(slices.Clone(order), func(n string) bool { return n == "Q" })
	if got, want := runs(f.trace), runs(slices.Concat(cal, order, order)); got != want {
		t.Fatalf("runs %s, want %s", got, want)
	}
	n := len(f.rates)
	tail := f.rates[n-8:]
	for i, r := range tail {
		if r != want[0] && r != want[1] && r != 50 && r != 80 || f.seeds[n-8+i] != 2 {
			t.Fatalf("common runs at %v, seeds %v; want rates %v and seed 2", tail, f.seeds[n-8:], want)
		}
	}
	if runs(f.trace[n-8:]) != runs(order) {
		t.Fatalf("common runs of %v, want the order %v", f.trace[n-8:], order)
	}
	for _, o := range outs {
		if len(o.Common) == 0 {
			t.Fatalf("%s has no common runs", o.Name)
		}
	}
}

// TestServedVoid: a run still flagged voids the try (ErrVoid through
// ErrFlagged), and Tries runs the block again; a later block without a
// group's common rates is refused.
func TestServedVoid(t *testing.T) {
	f, d, b := blockFake(t)
	b.Common = map[string][2]float64{"b": {100, 200}, "h": {50, 80}}
	f.stealAt = func(r float64) bool { return r == 80 }
	tries := 0
	held, n, voids, err := Tries(b.Number, func(int) error {
		tries++
		_, _, err := d.Served(b)
		return err
	})
	if held || n != 3 || tries != 3 || err != nil || len(voids) != 3 || !strings.Contains(voids[0], "B common rate 2 of h") {
		t.Fatalf("held %v after %d tries, %v, voids %q", held, n, err, voids)
	}
	_, d, b = blockFake(t)
	b.Common = map[string][2]float64{"b": {100, 200}}
	if _, _, err := d.Served(b); err == nil || errors.Is(err, ErrVoid) || !strings.Contains(err.Error(), "no common rates for group h") {
		t.Fatalf("missing common rates: %v", err)
	}
	d.Blocks = false
	if _, _, err := d.Served(b); err == nil {
		t.Fatal("a block outside block mode")
	}
}

// TestServedClamp: common rates above the ceiling are run and recorded at
// the ceiling.
func TestServedClamp(t *testing.T) {
	_, d, b := blockFake(t)
	d.Ceiling = 1000
	b.Common = map[string][2]float64{"b": {100, 200}, "h": {50, 5000}}
	outs, rates, err := d.Served(b)
	if err != nil {
		t.Fatal(err)
	}
	if rates["h"] != [2]float64{50, 1000} {
		t.Fatalf("rates %v, want h [50 1000]", rates)
	}
	for _, o := range outs {
		for _, c := range o.Common {
			if c.Rate > 1000 {
				t.Fatalf("%s: common run at %v above the ceiling", o.Name, c.Rate)
			}
		}
	}
}
