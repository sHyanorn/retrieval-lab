package main

import (
	"context"
	"encoding/json"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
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
		got, reason := capacity(100, 0, threshold(c.t, c.failRate, c.failRep, &calls))
		if math.Abs(got-c.want) > 1e-9 || reason != c.reason {
			t.Errorf("%s: capacity %g (%q), want %g (%q)", name, got, reason, c.want, c.reason)
		}
		if c.calls != nil && !slices.EqualFunc(calls, c.calls, func(a, b call) bool { return math.Abs(a.rate-b.rate) < 1e-9 && a.rep == b.rep }) {
			t.Errorf("%s: runs %v, want %v", name, calls, c.calls)
		}
	}
	var calls []call
	capacity(100, 0, threshold(1e9, 0, 0, &calls))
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
		"at least the ceiling": {ceiling: 150, t: 1e9, want: 150, reason: atLeastCeiling, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {150, 1}, {150, 1}, {150, 2}, {150, 3},
		}},
		"a confirming run at the ceiling misses": {ceiling: 150, t: 1e9, failRate: 150, failRep: 3, want: 147.5, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {150, 1}, {150, 1}, {150, 2}, {150, 3},
			{145, 1}, {147.5, 1}, {147.5, 1}, {147.5, 2}, {147.5, 3},
		}},
		"below the ceiling": {ceiling: 150, t: 130, want: 130, calls: []call{
			{40, 1}, {60, 1}, {80, 1}, {100, 1}, {120, 1}, {140, 1}, {130, 1}, {135, 1}, {130, 1}, {130, 2}, {130, 3},
		}},
		"ceiling among the first rates": {ceiling: 70, t: 1e9, want: 70, reason: atLeastCeiling, calls: []call{
			{40, 1}, {60, 1}, {70, 1}, {70, 1}, {70, 2}, {70, 3},
		}},
		"ceiling above three times the estimate": {ceiling: 1000, t: 1e9, reason: "no rate up to 3 times the estimate misses the SLO"},
	} {
		var calls []call
		got, reason := capacity(100, c.ceiling, threshold(c.t, c.failRate, c.failRep, &calls))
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

func TestSchedule(t *testing.T) {
	a, b := schedule(500, 1, 40*time.Second), schedule(500, 1, 40*time.Second)
	if !slices.Equal(a, b) || slices.Equal(a, schedule(500, 2, 40*time.Second)) {
		t.Fatal("a schedule is not a function of its seed alone")
	}
	if mean := float64(a[len(a)-1]) / float64(len(a)) / float64(time.Second); math.Abs(mean-1.0/500) > 0.03/500 {
		t.Errorf("mean gap %g s, want 1/500 within 3%%", mean)
	}
	if !slices.IsSorted(a) || a[len(a)-1] >= 40*time.Second {
		t.Error("due times out of order or beyond the run")
	}
	l := load{minWindow: 60 * time.Second, maxWindow: 180 * time.Second, minCount: 10000}
	for rate, want := range map[float64]time.Duration{1000: 60 * time.Second, 100: 100 * time.Second, 10: 180 * time.Second} {
		if got := l.window(rate); got != want {
			t.Errorf("window at %g per second: %v, want %v", rate, got, want)
		}
	}
}

func TestNearest(t *testing.T) {
	v := []float64{10, 3, 7, 1, 9, 2, 8, 4, 6, 5}
	for p, want := range map[float64]float64{0.5: 5, 0.9: 9, 0.91: 10, 0.99: 10, 0.1: 1} {
		if got := nearest(v, p); got == nil || *got != want {
			t.Errorf("p %g: %v, want %g", p, got, want)
		}
	}
	if got := nearest(append(v, math.Inf(1)), 0.99); got != nil {
		t.Errorf("p99 with an unanswered request: %v, want infinite", *got)
	}
}

// TestRun runs a short run against a server that answers q1 as expected,
// q2 with other hits, q3 with a 503, q4 too late and q5 as expected, so
// that three in five are answered and the median is finite.
func TestRun(t *testing.T) {
	hits := []serve.Hit{{ID: "a", Score: 0.5}, {ID: "b", Score: 0.25}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path == "/healthz" {
			return
		}
		var r serve.Request
		if err := json.NewDecoder(req.Body).Decode(&r); err != nil {
			t.Error(err)
		}
		resp := serve.Response{Hits: hits}
		switch r.Query {
		case "two":
			resp.Hits = hits[1:]
		case "three":
			http.Error(w, "busy", http.StatusServiceUnavailable)
			return
		case "four":
			time.Sleep(1300 * time.Millisecond)
		}
		json.NewEncoder(w).Encode(resp) //nolint:errcheck // the test fails on the client's side
	}))
	defer srv.Close()
	expect := []eval.Hit{{DocID: "a", Score: 0.5}, {DocID: "b", Score: 0.25}}
	l := load{
		url:     srv.URL,
		queries: queriesOf(t, 10, "bm25", "q1", "one", "q2", "two", "q3", "three", "q4", "four", "q5", "five"),
		k:       10, mode: "bm25",
		expect:    map[string][]eval.Hit{"q1": expect, "q2": expect, "q3": expect, "q4": expect, "q5": expect},
		warmup:    200 * time.Millisecond,
		minWindow: time.Second, maxWindow: time.Second, minCount: 1,
		timeout: time.Second, conns: 4,
	}
	s, recs, err := l.run(200, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]int{}
	mismatches := 0 // the warm-up's count too
	for _, r := range recs {
		if r.mismatch {
			mismatches++
		}
		if !r.inWindow {
			continue
		}
		want[r.query]++
		switch r.query {
		case "q1", "q5":
			if r.status != 200 || r.latency < 0 || r.mismatch {
				t.Errorf("%s: %+v", r.query, r)
			}
		case "q2":
			if r.status != 200 || !r.mismatch {
				t.Errorf("q2: %+v, want a mismatch", r)
			}
		case "q3":
			if r.status != http.StatusServiceUnavailable || r.latency >= 0 {
				t.Errorf("q3: %+v, want a 503 without latency", r)
			}
		case "q4":
			if r.status != 0 || r.latency >= 0 {
				t.Errorf("q4: %+v, want no response", r)
			}
		}
	}
	if s.Requests != want["q1"]+want["q2"]+want["q3"]+want["q4"]+want["q5"] || s.Mismatches != mismatches || mismatches <= want["q2"] || s.Statuses["503"] != want["q3"] || s.Statuses["0"] != want["q4"] {
		t.Errorf("summary %+v for requests %v", s, want)
	}
	if s.P99ms != nil || s.P50ms == nil {
		t.Errorf("p50 %v, p99 %v: want a finite p50 and an infinite p99", s.P50ms, s.P99ms)
	}
	if !slices.ContainsFunc(s.Invalid, func(r string) bool { return strings.Contains(r, "top 10 differs") }) {
		t.Errorf("invalid %v: want the mismatches named", s.Invalid)
	}
}

// TestWaitUntil runs waitUntil on a clock whose sleeps wake 999 µs late, as
// Go's runtime can, and whose every reading takes 1 µs: it must return
// within 2 µs of the due time, or at once when that has passed. A plain
// sleep returns 999 µs late.
func TestWaitUntil(t *testing.T) {
	base := time.Unix(0, 0)
	for _, ahead := range []time.Duration{50 * time.Millisecond, 1500 * time.Microsecond, 0, -time.Millisecond} {
		clock := base
		now := func() time.Time { clock = clock.Add(time.Microsecond); return clock }
		sleep := func(d time.Duration) { clock = clock.Add(d + 999*time.Microsecond) }
		waitUntil(base.Add(ahead), now, sleep)
		if want := max(ahead, 0); clock.Sub(base) < want || clock.Sub(base) > want+2*time.Microsecond {
			t.Errorf("due %v ahead: returned at %v, want %v to %v", ahead, clock.Sub(base), want, want+2*time.Microsecond)
		}
	}
}

// TestSendLag sends one request over a transport whose dial takes 50 ms: the
// lag must include it, since the protocol takes the lag to the actual send.
func TestSendLag(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte(`{"hits":[]}`)) //nolint:errcheck // the test fails on the client's side
	}))
	defer srv.Close()
	const dial = 50 * time.Millisecond
	tr := &http.Transport{DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
		time.Sleep(dial)
		return (&net.Dialer{}).DialContext(ctx, network, addr)
	}}
	defer tr.CloseIdleConnections()
	l := load{k: 10, mode: "bm25", timeout: time.Second}
	var rec request
	l.send(serve.Client{URL: srv.URL, HTTP: &http.Client{Transport: tr}}, &rec, queriesOf(t, 10, "bm25", "q1", "one")[0], time.Now())
	if rec.status != http.StatusOK || rec.lag < dial || rec.latency < rec.lag {
		t.Errorf("status %d, lag %v, latency %v: want 200 and a lag of at least the dial's %v", rec.status, rec.lag, rec.latency, dial)
	}
}

// queriesOf returns queries of pairs of ID and text, each request encoded
// for k hits in mode.
func queriesOf(t *testing.T, k int, mode string, pairs ...string) []query {
	t.Helper()
	var qs []query
	for i := 0; i < len(pairs); i += 2 {
		q, err := newQuery(pairs[i], pairs[i+1], nil, k, mode)
		if err != nil {
			t.Fatal(err)
		}
		qs = append(qs, q)
	}
	return qs
}
