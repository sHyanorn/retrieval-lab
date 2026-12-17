package main

import (
	"context"
	"encoding/json"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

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
// q2 with other hits, q3 with a 503, q4 too late, q5 as expected and q6
// degraded with the expected hits, so that four in six are answered and
// the median is finite.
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
		case "six":
			resp.Degraded = "dense: encoder failed"
		}
		json.NewEncoder(w).Encode(resp) //nolint:errcheck // the test fails on the client's side
	}))
	defer srv.Close()
	expect := []eval.Hit{{DocID: "a", Score: 0.5}, {DocID: "b", Score: 0.25}}
	l := load{
		url:     srv.URL,
		queries: queriesOf(t, 10, "bm25", "q1", "one", "q2", "two", "q3", "three", "q4", "four", "q5", "five", "q6", "six"),
		k:       10, mode: "bm25",
		expect:    map[string][]eval.Hit{"q1": expect, "q2": expect, "q3": expect, "q4": expect, "q5": expect, "q6": expect},
		warmup:    200 * time.Millisecond,
		minWindow: time.Second, maxWindow: time.Second, minCount: 1,
		timeout: time.Second, conns: 4,
	}
	// The test's own process stands in for the server, so its time over
	// the window is read.
	l.serverPID = os.Getpid()
	s, recs, err := l.run(200, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s.ServerCPUs == nil || *s.ServerCPUs < 0 || s.MajorFaults == nil {
		t.Errorf("server's time %v and faults %v over the window", s.ServerCPUs, s.MajorFaults)
	}
	ok := 0
	for _, r := range recs {
		if at := r.due + r.latency; r.status == 200 && r.latency >= 0 && at >= l.warmup && at < l.warmup+time.Second {
			ok++
		}
	}
	if s.Responses != ok || ok == 0 {
		t.Errorf("responses in the window %d, want %d", s.Responses, ok)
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
		case "q2", "q6":
			if r.status != 200 || !r.mismatch {
				t.Errorf("%s: %+v, want a mismatch", r.query, r)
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
	if s.Requests != want["q1"]+want["q2"]+want["q3"]+want["q4"]+want["q5"]+want["q6"] || s.Mismatches != mismatches || mismatches <= want["q2"]+want["q6"] || s.Statuses["503"] != want["q3"] || s.Statuses["0"] != want["q4"] {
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

// TestWindowCounts: the responses counted are the 200s that arrive within
// the window, whenever due, and the requests sent are those sent within
// it.
func TestWindowCounts(t *testing.T) {
	l := load{warmup: time.Second}
	win := 2 * time.Second
	ms := time.Millisecond
	recs := []request{
		{due: 900 * ms, latency: 200 * ms, status: 200},                               // due in the warm-up, arrives in the window: counted
		{due: 900 * ms, lag: 50 * ms, latency: 50 * ms, status: 200},                  // arrives in the warm-up
		{due: 1500 * ms, latency: 10 * ms, status: 200, inWindow: true},               // counted
		{due: 1500 * ms, latency: 10 * ms, status: 503, inWindow: true},               // not a 200
		{due: 1500 * ms, latency: -1, status: 0, inWindow: true},                      // no response
		{due: 2900 * ms, latency: 200 * ms, status: 200, inWindow: true},              // arrives after the window
		{due: 2950 * ms, lag: 60 * ms, latency: 70 * ms, status: 200, inWindow: true}, // sent after the window
	}
	s := summary{Statuses: map[string]int{}}
	l.summarize(&s, recs, win)
	if s.Responses != 2 || s.Sent != 4 {
		t.Fatalf("responses %d, sent %d; want 2 and 4", s.Responses, s.Sent)
	}
}
