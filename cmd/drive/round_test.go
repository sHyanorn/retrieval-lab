package main

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/driver"
	"github.com/sHyanorn/retrieval-lab/internal/probe"
)

// fakePod is a pod whose runs take the time cmd/load would give them on a
// clock of its own: warm-up, window and runOverhead. A configuration meets
// its SLO up to a rate of capacity[name] and serves at cpu[name] seconds of
// CPU per response.
type fakePod struct {
	t        *testing.T
	now      time.Time
	cur      *Config
	capacity map[string]float64
	cpu      map[string]float64
	mismatch int // the n-th run, from 1, has a response whose top 10 differs; 0 for none
	runs     []string
	starts   []string
	stops    []string
	running  map[string]bool
}

func (f *fakePod) Load(dir string, rate float64, _ uint64) (driver.LoadSummary, error) {
	f.runs = append(f.runs, f.cur.Name)
	d, err := loadTimes(f.cur, rate)
	if err != nil {
		return driver.LoadSummary{}, err
	}
	f.now = f.now.Add(d + runOverhead)
	n := int(math.Round(rate * 60))
	mismatches, invalid := 0, []string{}
	if len(f.runs) == f.mismatch {
		mismatches, invalid = 3, []string{"3 responses whose top 10 differs from the in-process one"}
	}
	if err := os.MkdirAll(filepath.Join(dir, "load"), 0o755); err != nil {
		return driver.LoadSummary{}, err
	}
	if err := write(filepath.Join(dir, "load", "summary.json"), map[string]any{"mismatches": mismatches}); err != nil {
		return driver.LoadSummary{}, err
	}
	p99 := 5.0
	if rate > f.capacity[f.cur.Name] {
		p99 = 1000
	}
	cpu := f.cpu[f.cur.Name] * float64(n)
	return driver.LoadSummary{Rate: rate, P50ms: &p99, P99ms: &p99, Invalid: invalid, ServerCPUs: &cpu, Responses: n}, nil
}

func (f *fakePod) CPU() (probe.CPUReading, error) {
	return probe.CPUReading{Slowest: 100 * time.Millisecond}, nil
}
func (f *fakePod) Memory() (float64, error) { return 100, nil }
func (f *fakePod) Stall() (func() (probe.Stalls, error), error) {
	return func() (probe.Stalls, error) { return probe.Stalls{}, nil }, nil
}
func (f *fakePod) Counters() (probe.Counters, error) {
	return probe.Counters{CPU: map[int]probe.CPUTime{0: {Total: uint64(1000 * len(f.runs))}}}, nil
}
func (f *fakePod) Server() (probe.Proc, error) { return probe.Proc{PID: 7, Start: 1}, nil }
func (f *fakePod) Machine() (probe.Machine, error) {
	return probe.Machine{CPUModel: "M", CPUs: []int{0}}, nil
}
func (f *fakePod) Idle() (time.Duration, bool, error) {
	return time.Second, true, nil
}

func (f *fakePod) start(c *Config) error {
	if f.running[c.Name] {
		f.t.Errorf("%s started twice", c.Name)
	}
	f.running[c.Name] = true
	f.starts = append(f.starts, c.Name)
	return nil
}
func (f *fakePod) stop(c *Config) error {
	if f.running[c.Name] {
		f.stops = append(f.stops, c.Name)
	}
	f.running[c.Name] = false
	return nil
}
func (f *fakePod) choose(c *Config) { f.cur = c }

// config is a configuration of the fake round with its mean and p99 in
// process and its SLO, in ms.
func config(t *testing.T, name, group string, mean, p99, slo float64) Config {
	f := filepath.Join(t.TempDir(), "build")
	if err := os.WriteFile(f, make([]byte, 8192), 0o644); err != nil {
		t.Fatal(err)
	}
	return Config{Name: name, Groups: []string{group}, Addr: "a", Files: []string{f}, MeanMS: mean, P99MS: p99, SLOMS: slo,
		Load: []string{"-mode", "dense"}}
}

// fakeRound runs round on plan with f from start; it returns round.json
// and round's error.
func fakeRound(t *testing.T, plan Plan, f *fakePod) (roundFile, error) {
	t.Helper()
	plan.Out = t.TempDir()
	f.t, f.running = t, map[string]bool{}
	d := &driver.Driver{Env: f, Ref: driver.References{CPU: 100 * time.Millisecond, Memory: 100}, Machine: probe.Machine{CPUModel: "M", CPUs: []int{0}}}
	rec := newRecord(plan)
	err := round(plan, d, f, 8, rec, func() time.Time { return f.now })
	var got roundFile
	b, rerr := os.ReadFile(filepath.Join(plan.Out, "round.json"))
	if rerr != nil {
		t.Fatalf("round.json: %v (round: %v)", rerr, err)
	}
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatal(err)
	}
	return got, err
}

// TestLoadTimes: warm-up and window as cmd/load sets them, from its
// defaults or the configuration's arguments.
func TestLoadTimes(t *testing.T) {
	c := &Config{Name: "c"}
	for _, tc := range []struct {
		rate float64
		want time.Duration
	}{{1000, 80 * time.Second}, {100, 120 * time.Second}, {20, 200 * time.Second}, {0, 200 * time.Second}} {
		if got, err := loadTimes(c, tc.rate); err != nil || got != tc.want {
			t.Errorf("rate %v: %v %v, want %v", tc.rate, got, err, tc.want)
		}
	}
	c.Load = []string{"-warmup", "2s", "-min-window=5s", "-max-window", "10s", "-min-count", "100"}
	if got, err := loadTimes(c, 50); err != nil || got != 7*time.Second {
		t.Errorf("short windows: %v %v", got, err)
	}
	if got, err := loadTimes(c, 1); err != nil || got != 12*time.Second {
		t.Errorf("short windows at a low rate: %v %v", got, err)
	}
	c.Load = []string{"-warmup", "two"}
	if _, err := loadTimes(c, 1); err == nil {
		t.Error("a warm-up that does not parse passed")
	}
}

// TestEstimate: the time rule's estimate of a capacity step and its later
// runs (D064), for a dense configuration, an end-to-end one from the text
// with NQ's BM25 and an encoder, and mxbai's end to end, whose p99 in
// process exceeds its SLO.
func TestEstimate(t *testing.T) {
	sec := func(d time.Duration) float64 { return d.Seconds() }
	dense := &Config{Name: "dense"}
	// Mean 1 ms in process: C_inproc 8,000/s, every window 60 s.
	got, err := estimate(dense, 8000, false, attemptsR0)
	if want := 27 * (80.0 + 7) * attemptsR0; err != nil || math.Abs(sec(got)-want) > 1e-6 {
		t.Errorf("dense: %v %v, want %.0f s", got, err, want)
	}
	// End to end at 100 ms in process: C_inproc 80/s; the calibration run
	// at 4/s and the others at 21.3/s all take the longest window, 180 s.
	e2e := &Config{Name: "e2e"}
	got, err = estimate(e2e, 80, false, attemptsR0)
	if want := 27 * (200.0 + 7) * attemptsR0; err != nil || math.Abs(sec(got)-want) > 1e-6 {
		t.Errorf("e2e: %v %v, want %.0f s", got, err, want)
	}
	// Above its SLO in process: five runs in its capacity step, not 20.
	got, err = estimate(e2e, 40, true, attemptsR0)
	if want := 12 * (200.0 + 7) * attemptsR0; err != nil || math.Abs(sec(got)-want) > 1e-6 {
		t.Errorf("e2e above its SLO: %v %v, want %.0f s", got, err, want)
	}
	// At 400/s the calibration run (20/s) takes the longest window and the
	// others (106.7/s) 93.75 s.
	got, err = estimate(e2e, 400, false, 1.5)
	if want := (200 + 26*(20+93.75) + 27*7.0) * 1.5; err != nil || math.Abs(sec(got)-want) > 1e-6 {
		t.Errorf("e2e at 400/s: %v %v, want %.2f s", got, err, want)
	}
	// The reserve: group a's common rates from its lowest capacity, 50 and
	// 80/s (180 and 125 s windows), group d's from its C_est, none having
	// a capacity: 25 and 40/s, the longest window.
	a1, a2, d1 := &Config{Name: "a1", Groups: []string{"a"}}, &Config{Name: "a2", Groups: []string{"a"}}, &Config{Name: "d1", Groups: []string{"d"}}
	out := map[string]*Outcome{"a1": {Outcome: driver.Outcome{Capacity: 100, CEst: 300}}, "a2": {Outcome: driver.Outcome{Capacity: 400, CEst: 500}},
		"d1": {Outcome: driver.Outcome{CEst: 50}}}
	res, err := reserve([]*Config{a1, a2, d1}, out, 1)
	if want := 2*(3*(200+145+14.0)+207) + 3*(200+200+14.0) + 207; err != nil || math.Abs(sec(res)-want) > 1e-6 {
		t.Errorf("reserve: %v %v, want %.0f s", res, err, want)
	}
	// A group without a capacity or a C_est is reserved at the longest window.
	out["d1"].CEst = 0
	if res, err := reserve([]*Config{d1}, out, 2); err != nil || math.Abs(sec(res)-2*(3*(400+14.0)+207)) > 1e-6 {
		t.Errorf("reserve without a rate: %v %v", res, err)
	}
	// Attempts per run: R0's at least, else the round's own.
	if a := attempts(nil); a != attemptsR0 {
		t.Errorf("attempts of no run %v", a)
	}
	runs := []driver.Run{{Attempt: 1}, {Attempt: 2}, {Attempt: 3}, {Attempt: 1}}
	if a := attempts(runs); a != 2 {
		t.Errorf("attempts %v, want 2", a)
	}
	if a := attempts([]driver.Run{{Attempt: 1}, {Attempt: 1}}); a != attemptsR0 {
		t.Errorf("attempts %v, want R0's", a)
	}
}

func basePlan(t *testing.T) Plan {
	// Two end-to-end configurations, the first above its SLO in process,
	// then three dense ones.
	return Plan{Round: "R1", Configs: []Config{
		config(t, "e2e-1", "d", 150, 240, 100),
		config(t, "e2e-2", "d", 100, 90, 100),
		config(t, "dense-1", "a", 1, 3, 10),
		config(t, "dense-2", "a", 1, 3, 10),
		config(t, "dense-3", "a", 1, 3, 10),
	}}
}

func newFakePod() *fakePod {
	return &fakePod{now: time.Unix(1_800_000_000, 0),
		capacity: map[string]float64{"e2e-1": 0, "e2e-2": 40, "dense-1": 2000, "dense-2": 3000, "dense-3": 2500},
		cpu:      map[string]float64{"e2e-1": 0.2, "e2e-2": 0.1, "dense-1": 0.004, "dense-2": 0.004, "dense-3": 0.004}}
}

// TestRoundToItsEnd: without a deadline every configuration is measured,
// and round.json lists none skipped and no stop.
func TestRoundToItsEnd(t *testing.T) {
	f := newFakePod()
	got, err := fakeRound(t, basePlan(t), f)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Outcomes) != 5 || len(got.Skipped) != 0 || got.Stopped != "" || got.Deadline != "" || got.Runs == 0 {
		t.Fatalf("round.json %+v", got)
	}
	for _, o := range got.Outcomes {
		if o.Common[0] <= 0 || o.FilePages == 0 {
			t.Errorf("%s: common rates %v, file pages %d", o.Name, o.Common, o.FilePages)
		}
	}
	if !got.Outcomes[0].InProcess || got.Outcomes[1].Capacity <= 0 {
		t.Errorf("outcomes %+v", got.Outcomes[:2])
	}
}

// TestTimeRule: with time for the two end-to-end configurations and the
// first dense one, the other two are skipped; the three measured get their
// common rates and working sets, round.json lists the two skipped, and
// round returns errTime (status 5).
func TestTimeRule(t *testing.T) {
	// How long the whole round and the first three steps take.
	f := newFakePod()
	if _, err := fakeRound(t, basePlan(t), f); err != nil {
		t.Fatal(err)
	}
	total := f.now.Sub(time.Unix(1_800_000_000, 0))
	if total < 3*time.Hour {
		t.Fatalf("the fake round takes %v", total)
	}
	// A deadline that holds the first three configurations' estimates but
	// not the fourth's on top: try deadlines downward until dense-1 is the
	// last one measured.
	var got roundFile
	var err error
	found := false
	for h := total; h > 0; h -= 5 * time.Minute {
		f = newFakePod()
		plan := basePlan(t)
		plan.Deadline = f.now.Add(h).Unix()
		got, err = fakeRound(t, plan, f)
		if len(got.Skipped) == 2 {
			found = true
			if !errors.Is(err, errTime) {
				t.Fatalf("round: %v, want errTime", err)
			}
			break
		}
	}
	if !found {
		t.Fatal("no deadline skipped exactly two configurations")
	}
	if !slices.Equal(got.Skipped, []string{"dense-2", "dense-3"}) || got.Stopped != "" || got.Deadline == "" {
		t.Fatalf("round.json %+v", got)
	}
	var names []string
	for _, o := range got.Outcomes {
		names = append(names, o.Name)
		if o.Common[0] <= 0 || o.FilePages == 0 {
			t.Errorf("%s: common rates %v, file pages %d", o.Name, o.Common, o.FilePages)
		}
	}
	if !slices.Equal(names, []string{"e2e-1", "e2e-2", "dense-1"}) {
		t.Errorf("measured %v", names)
	}
	// No run of a skipped configuration; its server stopped with the others.
	if slices.Contains(f.runs, "dense-2") || slices.Contains(f.runs, "dense-3") {
		t.Errorf("a skipped configuration ran: %v", f.runs)
	}
	if !slices.Contains(f.stops, "dense-2") || f.running["dense-2"] {
		t.Errorf("stops %v", f.stops)
	}
	// Group a's common rates come from dense-1 alone: 0.5 and 0.8 times its
	// capacity.
	if c := got.Outcomes[2].Common; c[0] != 0.5*got.Outcomes[2].Capacity || c[1] != 0.8*got.Outcomes[2].Capacity {
		t.Errorf("dense-1's common rates %v, capacity %v", c, got.Outcomes[2].Capacity)
	}
}

// TestTimeRuleSkipsAndGoesOn: a configuration that does not fit is skipped
// and a later one that fits still runs.
func TestTimeRuleSkipsAndGoesOn(t *testing.T) {
	f := newFakePod()
	plan := basePlan(t)
	// e2e-2's step alone takes 27 runs of 207 s, about 1.9 h at R0's
	// attempts; the dense ones, 87 s runs, about 0.8 h each with their
	// later runs.
	plan.Deadline = f.now.Add(2*time.Hour + timeMargin).Unix()
	got, err := fakeRound(t, plan, f)
	if !errors.Is(err, errTime) {
		t.Fatalf("round: %v", err)
	}
	if !slices.Contains(got.Skipped, "e2e-2") || len(got.Outcomes) == 0 || got.Outcomes[0].Name != "e2e-1" {
		t.Fatalf("round.json %+v", got)
	}
	if slices.Contains(f.runs, "e2e-2") || !slices.Contains(f.runs, "dense-1") {
		t.Errorf("runs %v", f.runs)
	}
}

// TestMismatchStops: the run in which a response's top 10 differs is the
// last run: no other attempt and no other configuration runs, round.json
// holds the configurations whose capacity steps ended and the reason, and
// round returns errMismatch (status 4).
func TestMismatchStops(t *testing.T) {
	full := newFakePod()
	if _, err := fakeRound(t, basePlan(t), full); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1, 6, 40} {
		f := newFakePod()
		f.mismatch = n
		got, err := fakeRound(t, basePlan(t), f)
		if !errors.Is(err, errMismatch) {
			t.Fatalf("run %d: round %v, want errMismatch", n, err)
		}
		if !slices.Equal(f.runs, full.runs[:n]) {
			t.Errorf("run %d: runs %v, want the round to stop after it", n, f.runs)
		}
		if !strings.Contains(got.Stopped, "3 responses whose top 10 differs") || !strings.Contains(got.Stopped, f.runs[n-1]) {
			t.Errorf("run %d: stopped %q", n, got.Stopped)
		}
		// The configurations whose capacity steps ended before that run's
		// configuration's began: e2e-1's are runs 1 to 5.
		var want, names []string
		for _, r := range full.runs[:n-1] {
			if r != f.runs[n-1] && !slices.Contains(want, r) {
				want = append(want, r)
			}
		}
		for _, o := range got.Outcomes {
			names = append(names, o.Name)
		}
		if !slices.Equal(names, want) || n == 6 && !slices.Equal(names, []string{"e2e-1"}) {
			t.Errorf("run %d: outcomes %v, want %v", n, names, want)
		}
	}
	// In the last run of the round, the working sets' last.
	f := newFakePod()
	if _, err := fakeRound(t, basePlan(t), f); err != nil {
		t.Fatal(err)
	}
	last := len(f.runs)
	f = newFakePod()
	f.mismatch = last
	got, err := fakeRound(t, basePlan(t), f)
	if !errors.Is(err, errMismatch) || len(f.runs) != last || len(got.Outcomes) != 5 || got.Stopped == "" {
		t.Errorf("a mismatch in the last run: %v, %d runs, round.json %+v", err, len(f.runs), got)
	}
}

// TestRecordOnSignal: what a signal writes, and that it does not replace
// the round's last write.
func TestRecordOnSignal(t *testing.T) {
	plan := Plan{Round: "R1", Out: t.TempDir(), Deadline: 1_800_000_000}
	rec := newRecord(plan)
	rec.set([]*Outcome{{Outcome: driver.Outcome{Name: "x", Capacity: 5}}}, 9)
	rec.skip("y")
	if err := rec.finish("stopped by signal terminated at T"); err != nil {
		t.Fatal(err)
	}
	if err := rec.finish("later"); err != nil {
		t.Fatal(err)
	}
	var got roundFile
	b, err := os.ReadFile(filepath.Join(plan.Out, "round.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatal(err)
	}
	if got.Stopped != "stopped by signal terminated at T" || got.Runs != 9 || len(got.Outcomes) != 1 || got.Outcomes[0].Capacity != 5 ||
		!slices.Equal(got.Skipped, []string{"y"}) || got.Deadline != "2027-01-15T08:00:00Z" {
		t.Errorf("round.json %s", b)
	}
}

// TestSignalWritesRound: drive, sent SIGTERM, writes round.json with what
// it holds and the signal, and exits with status 143.
func TestSignalWritesRound(t *testing.T) {
	if dir := os.Getenv("DRIVE_SIGNAL_TEST"); dir != "" {
		rec := newRecord(Plan{Round: "R1", Out: dir})
		rec.set([]*Outcome{{Outcome: driver.Outcome{Name: "x", Capacity: 5}}}, 3)
		rec.onSignal()
		if err := os.WriteFile(filepath.Join(dir, "ready"), nil, 0o644); err != nil {
			os.Exit(1)
		}
		time.Sleep(time.Minute)
		os.Exit(0)
	}
	dir := t.TempDir()
	cmd := exec.Command(os.Args[0], "-test.run=^TestSignalWritesRound$")
	cmd.Env = append(os.Environ(), "DRIVE_SIGNAL_TEST="+dir)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	for end := time.Now().Add(30 * time.Second); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
		if _, err := os.Stat(filepath.Join(dir, "ready")); err == nil {
			break
		}
	}
	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	err := cmd.Wait()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 143 {
		t.Fatalf("drive exited with %v, want status 143", err)
	}
	var got roundFile
	if err := readJSON(filepath.Join(dir, "round.json"), &got); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(got.Stopped, "stopped by signal terminated at ") || len(got.Outcomes) != 1 || got.Runs != 3 {
		t.Errorf("round.json %+v", got)
	}
}

// signalAt is a fakePod that, at the start of the first run whose
// directory holds at, writes round.json as drive does on a signal, and
// keeps the number of runs ended then.
type signalAt struct {
	*fakePod
	rec   *record
	at    string
	ended int // -1 until the signal
}

func (s *signalAt) Load(dir string, rate float64, seed uint64) (driver.LoadSummary, error) {
	if s.ended < 0 && strings.Contains(dir, s.at) {
		s.ended = len(s.runs)
		if err := s.rec.finish("stopped by signal terminated at T"); err != nil {
			return driver.LoadSummary{}, err
		}
	}
	return s.fakePod.Load(dir, rate, seed)
}

// TestSignalDuringCommonRates: a signal at the first run of group d's
// common rates, or of its upper rate, writes round.json with the group's
// rates for each of its configurations and the runs ended by then.
func TestSignalDuringCommonRates(t *testing.T) {
	full, err := fakeRound(t, basePlan(t), newFakePod())
	if err != nil {
		t.Fatal(err)
	}
	for _, at := range []string{"common-d-1", "common-d-2"} {
		plan := basePlan(t)
		plan.Out = t.TempDir()
		f := newFakePod()
		f.t, f.running = t, map[string]bool{}
		rec := newRecord(plan)
		env := &signalAt{fakePod: f, rec: rec, at: at, ended: -1}
		d := &driver.Driver{Env: env, Ref: driver.References{CPU: 100 * time.Millisecond, Memory: 100}, Machine: probe.Machine{CPUModel: "M", CPUs: []int{0}}}
		if err := round(plan, d, f, 8, rec, func() time.Time { return f.now }); err != nil {
			t.Fatal(err)
		}
		var got roundFile
		if err := readJSON(filepath.Join(plan.Out, "round.json"), &got); err != nil {
			t.Fatal(err)
		}
		if env.ended < 0 || !strings.HasPrefix(got.Stopped, "stopped by signal") || got.Runs != env.ended || len(got.Outcomes) != len(full.Outcomes) {
			t.Fatalf("%s: round.json stopped %q with %d runs and %d outcomes; want the signal's, %d runs and %d outcomes", at, got.Stopped, got.Runs, len(got.Outcomes), env.ended, len(full.Outcomes))
		}
		for i, o := range got.Outcomes {
			if o.CommonGroup == "d" && o.Common != full.Outcomes[i].Common {
				t.Errorf("%s: %s has common rates %v, want the group's %v", at, o.Name, o.Common, full.Outcomes[i].Common)
			}
		}
	}
}
