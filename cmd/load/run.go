package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptrace"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/probe"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

// load is what every run of an invocation shares.
type load struct {
	url       string
	queries   []query // in the order drawn from the order seed
	k         int
	mode      string
	expect    map[string][]eval.Hit // the in-process top 10 per query; nil: not checked
	warmup    time.Duration
	minWindow time.Duration
	maxWindow time.Duration
	minCount  int           // requests the window holds at least, within maxWindow
	timeout   time.Duration // after the due time
	conns     int
	serverPID int // 0: none
	target    target
}

type query struct {
	id, text string
	vector   []float32
	body     []byte // the request, encoded before the run
}

// schedule returns the due times of a run at rate per second with seed:
// Poisson arrivals, the gaps exponential, over warmup and the window.
func schedule(rate float64, seed uint64, total time.Duration) []time.Duration {
	r := rand.New(rand.NewPCG(seed, 0))
	var due []time.Duration
	t := 0.0
	for {
		t += r.ExpFloat64() / rate
		d := time.Duration(t * float64(time.Second))
		if d >= total {
			return due
		}
		due = append(due, d)
	}
}

// window is the length of the measured window at rate: the longer of
// minWindow and the time minCount requests take, at most maxWindow.
func (l *load) window(rate float64) time.Duration {
	need := time.Duration(float64(l.minCount) / rate * float64(time.Second))
	return min(max(l.minWindow, need), l.maxWindow)
}

// request is the record of one request. Latency is -1 for a request
// without a response, one that timed out or got another status than 200.
type request struct {
	query    string
	due, lag time.Duration
	latency  time.Duration
	status   int  // 0 when no response came
	inWindow bool // due within the window
	mismatch bool // its top 10 differs from the in-process one, or it is degraded
}

// summary is the outcome of one run.
type summary struct {
	Rate          float64        `json:"rate"`
	Seed          uint64         `json:"seed"`
	WindowSeconds float64        `json:"window_s"`
	Requests      int            `json:"requests"` // due within the window
	AchievedRate  float64        `json:"achieved_rate"`
	P50ms         *float64       `json:"p50_ms"` // null: infinite
	P99ms         *float64       `json:"p99_ms"`
	P999ms        *float64       `json:"p999_ms,omitempty"` // only from 10,000 requests or more
	LagP99ms      float64        `json:"lag_p99_ms"`
	Statuses      map[string]int `json:"statuses"` // "0" for no response
	Mismatches    int            `json:"mismatches"`
	Overloaded    bool           `json:"overloaded"` // over 1% of the window answered 503 or not in time
	NewConns      int64          `json:"new_conns"`
	MajorFaults   *int64         `json:"major_faults,omitempty"`
	// ServerCPUs is the server's user and system time over the window, from
	// /proc/PID/stat, and Responses the responses with status 200 that
	// arrived within the window: the calibration run's C_est divides the
	// server's vCPUs by ServerCPUs over Responses (D050).
	ServerCPUs *float64 `json:"server_cpu_s,omitempty"`
	Responses  int      `json:"responses_in_window"`
	// Sent is the requests sent within the window, whenever due, which the
	// achieved rate counts.
	Sent    int      `json:"sent_in_window"`
	AnonKB  *int64   `json:"anon_kb,omitempty"`
	FileKB  *int64   `json:"file_kb,omitempty"`
	Invalid []string `json:"invalid"`
}

// run sends one run at rate with seed and returns its summary and the
// record of every request, due time order.
func (l *load) run(rate float64, seed uint64) (summary, []request, error) {
	win := l.window(rate)
	due := schedule(rate, seed, l.warmup+win)
	var dials atomic.Int64
	tr := &http.Transport{
		MaxIdleConnsPerHost: l.conns,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			dials.Add(1)
			return (&net.Dialer{}).DialContext(ctx, network, addr)
		},
	}
	defer tr.CloseIdleConnections()
	client := serve.Client{URL: l.url, HTTP: &http.Client{Transport: tr}}
	if err := openPool(client, l.conns); err != nil {
		return summary{}, nil, err
	}
	if d := dials.Swap(0); d != int64(l.conns) {
		return summary{}, nil, fmt.Errorf("the pool opened %d connections, want %d", d, l.conns)
	}
	s := summary{Rate: rate, Seed: seed, WindowSeconds: win.Seconds(), Statuses: map[string]int{}}
	recs := make([]request, len(due))
	var wg sync.WaitGroup
	var faults, ticks int64
	var err error
	start := time.Now()
	waitFor := func(d time.Duration) { waitUntil(start.Add(d), time.Now, time.Sleep) }
	windowStarted := false
	for i, d := range due {
		if !windowStarted && d >= l.warmup && l.serverPID != 0 {
			waitFor(l.warmup)
			if faults, ticks, err = l.serverStat(); err != nil {
				break
			}
		}
		windowStarted = windowStarted || d >= l.warmup
		waitFor(d)
		q := l.queries[i%len(l.queries)]
		recs[i] = request{query: q.id, due: d, inWindow: d >= l.warmup, latency: -1}
		wg.Go(func() { l.send(client, &recs[i], q, start) })
	}
	if err == nil && l.serverPID != 0 {
		// At the end of the window, with requests still in flight.
		waitFor(l.warmup + win)
		var end, endTicks, anon, file int64
		if end, endTicks, err = l.serverStat(); err == nil {
			anon, file, err = l.rss()
		}
		f, cpu := end-faults, float64(endTicks-ticks)/probe.TicksPerSecond
		s.MajorFaults, s.ServerCPUs, s.AnonKB, s.FileKB = &f, &cpu, &anon, &file
	}
	wg.Wait()
	if err != nil {
		return s, recs, err
	}
	s.NewConns = dials.Load()
	l.summarize(&s, recs, win)
	return s, recs, nil
}

// spin is how long before a due time waitUntil stops sleeping. Go's
// runtime sleeps in epoll_wait, whose timeout is whole milliseconds
// (runtime/netpoll_epoll.go), so time.Sleep alone wakes up to 1 ms late.
const spin = 2 * time.Millisecond

// waitUntil returns once now reaches t: it sleeps until spin before t,
// then spins on the clock, yielding so that other goroutines on its P run.
func waitUntil(t time.Time, now func() time.Time, sleep func(time.Duration)) {
	if d := t.Sub(now()) - spin; d > 0 {
		sleep(d)
	}
	for now().Before(t) {
		runtime.Gosched()
	}
}

// openPool opens n keep-alive connections before the warm-up: each of n
// concurrent requests holds its connection until all n hold one, so no
// request can reuse another's.
func openPool(c serve.Client, n int) error {
	var wg, held sync.WaitGroup
	held.Add(n)
	errs := make([]error, n)
	for i := range n {
		wg.Go(func() {
			// GotConn runs in this goroutine; a request that fails before it
			// leaves the barrier here instead.
			got := false
			trace := &httptrace.ClientTrace{GotConn: func(httptrace.GotConnInfo) { got = true; held.Done(); held.Wait() }}
			req, err := http.NewRequestWithContext(httptrace.WithClientTrace(context.Background(), trace), http.MethodGet, c.URL+"/healthz", nil)
			var res *http.Response
			if err == nil {
				res, err = c.HTTP.Do(req)
			}
			if !got {
				held.Done()
			}
			if err == nil {
				_, err = io.Copy(io.Discard, res.Body)
				err = errors.Join(err, res.Body.Close())
				if res.StatusCode != http.StatusOK {
					err = fmt.Errorf("healthz: status %d", res.StatusCode)
				}
			}
			errs[i] = err
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// send sends q and fills in rec; the deadline is timeout after the due time.
// The lag runs to the moment the request, encoded before the run, has its
// connection, just before it is written; a request that never gets one
// keeps the lag to the start of its goroutine.
func (l *load) send(c serve.Client, rec *request, q query, start time.Time) {
	dueAt := start.Add(rec.due)
	ctx, cancel := context.WithDeadline(context.Background(), dueAt.Add(l.timeout))
	defer cancel()
	rec.lag = time.Since(dueAt)
	// GotConn runs in this goroutine, within SearchContext.
	ctx = httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{GotConn: func(httptrace.GotConnInfo) { rec.lag = time.Since(dueAt) }})
	hits, status, err := l.target.post(ctx, c.HTTP, c.URL, q.body)
	rec.status = status
	// A degraded response answers from one branch of the hybrid search, so
	// it is not the in-process answer, whatever its hits (D067).
	degraded := errors.Is(err, errDegraded)
	if err != nil && !degraded || status != http.StatusOK {
		return
	}
	rec.latency = time.Since(dueAt)
	rec.mismatch = degraded
	if l.expect != nil && !degraded {
		// A query the in-process run has no line for expects no hits.
		rec.mismatch = !sameTop(hits, l.expect[q.id])
	}
}

// sameTop reports whether the first 10 hits equal the in-process ones, by
// document and by score as a run file prints it.
func sameTop(got, want []eval.Hit) bool {
	got = got[:min(10, len(got))]
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i].DocID != want[i].DocID || eval.Printed(got[i].Score) != want[i].Score {
			return false
		}
	}
	return true
}

// summarize fills in s from the requests due within the window: exact
// percentiles by nearest rank, a request without a response counting as
// infinitely slow, and the conditions of an invalid run that the load
// generator sees (BENCHMARKS.md, Serving protocol, Invalid runs). A
// mismatch or a 5xx other than 503 makes the run invalid in the warm-up
// too. The achieved rate is held to the requests the schedule puts in the
// window, since a Poisson schedule's own count varies around the rate.
func (l *load) summarize(s *summary, recs []request, win time.Duration) {
	var lat, lag []float64
	sent := 0 // sent within the window, whenever due
	errors5xx := map[int]int{}
	for _, r := range recs {
		if at := r.due + r.lag; at >= l.warmup && at < l.warmup+win {
			sent++
		}
		if at := r.due + r.latency; r.status == http.StatusOK && r.latency >= 0 && at >= l.warmup && at < l.warmup+win {
			s.Responses++
		}
		if r.mismatch {
			s.Mismatches++
		}
		if r.status >= 500 && r.status != http.StatusServiceUnavailable {
			errors5xx[r.status]++
		}
		if !r.inWindow {
			continue
		}
		s.Statuses[strconv.Itoa(r.status)]++
		lag = append(lag, ms(r.lag))
		if r.latency < 0 {
			lat = append(lat, math.Inf(1))
		} else {
			lat = append(lat, ms(r.latency))
		}
	}
	s.Requests = len(lat)
	s.Overloaded = float64(s.Statuses["503"]+s.Statuses["0"]) > 0.01*float64(s.Requests)
	s.Sent = sent
	s.AchievedRate = float64(sent) / win.Seconds()
	s.P50ms, s.P99ms = nearest(lat, 0.5), nearest(lat, 0.99)
	if len(lat) >= 10000 {
		s.P999ms = nearest(lat, 0.999)
	}
	if p := nearest(lag, 0.99); p != nil {
		s.LagP99ms = *p
	}
	s.Invalid = []string{}
	if s.LagP99ms > 1 {
		s.Invalid = append(s.Invalid, fmt.Sprintf("p99 of the send lag %.3f ms, above 1 ms", s.LagP99ms))
	}
	if float64(sent) < 0.99*float64(s.Requests) {
		s.Invalid = append(s.Invalid, fmt.Sprintf("%d requests sent within the window, below 99%% of the %d due in it", sent, s.Requests))
	}
	for c, n := range errors5xx {
		s.Invalid = append(s.Invalid, fmt.Sprintf("%d responses with status %d", n, c))
	}
	if s.Mismatches > 0 {
		s.Invalid = append(s.Invalid, fmt.Sprintf("%d responses whose top 10 differs from the in-process one", s.Mismatches))
	}
	if s.MajorFaults != nil && *s.MajorFaults > 0 {
		s.Invalid = append(s.Invalid, fmt.Sprintf("%d major page faults of the server in the window", *s.MajorFaults))
	}
	slices.Sort(s.Invalid)
}

func ms(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }

// nearest is the p-quantile by nearest rank, the ⌈p·n⌉-th of the sorted
// values; nil when it is infinite or there are no values.
func nearest(v []float64, p float64) *float64 {
	if len(v) == 0 {
		return nil
	}
	s := slices.Sorted(slices.Values(v))
	x := s[int(math.Ceil(p*float64(len(s))))-1]
	if math.IsInf(x, 1) {
		return nil
	}
	return &x
}

// serverStat reads the server's major page faults, field 12 of
// /proc/PID/stat, and its user and system time in ticks, fields 14 and 15,
// which the idle wait reads too.
func (l *load) serverStat() (faults, ticks int64, err error) {
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", l.serverPID))
	if err != nil {
		return 0, 0, err
	}
	// The command name, field 2, is in parentheses and may hold spaces.
	f := strings.Fields(string(raw[strings.LastIndexByte(string(raw), ')')+1:]))
	if faults, err = strconv.ParseInt(f[9], 10, 64); err != nil {
		return 0, 0, err
	}
	utime, err := strconv.ParseInt(f[11], 10, 64)
	if err != nil {
		return 0, 0, err
	}
	stime, err := strconv.ParseInt(f[12], 10, 64)
	return faults, utime + stime, err
}

// rss reads the server's anonymous and other resident memory from
// /proc/PID/smaps_rollup, in kB.
func (l *load) rss() (anon, file int64, err error) {
	f, err := os.Open(fmt.Sprintf("/proc/%d/smaps_rollup", l.serverPID))
	if err != nil {
		return 0, 0, err
	}
	defer f.Close() //nolint:errcheck // read-only
	var total int64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) != 3 {
			continue
		}
		v, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			return 0, 0, err
		}
		switch fields[0] {
		case "Rss:":
			total = v
		case "Anonymous:":
			anon = v
		}
	}
	return anon, total - anon, sc.Err()
}
