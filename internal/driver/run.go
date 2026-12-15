// Package driver runs the serving protocol's runs on a pod (docs/BENCHMARKS.md,
// Serving protocol): it wraps each run of cmd/load in the drain wait and
// the probes, decides from them whether a run is invalid or flagged, runs
// it again as the protocol allows, searches for capacities, orders the
// runs of a round and of D046's blocks, and measures working sets.
package driver

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/probe"
)

// LoadSummary is what the driver reads of a run's summary.json from
// cmd/load.
type LoadSummary struct {
	Rate       float64  `json:"rate"`
	P50ms      *float64 `json:"p50_ms"` // nil: infinite
	P99ms      *float64 `json:"p99_ms"` // nil: infinite
	Overloaded bool     `json:"overloaded"`
	Invalid    []string `json:"invalid"`
	// ServerCPUs is the server's CPU time over the window, nil when
	// cmd/load was not given the server's process, and Responses the
	// responses with status 200 that arrived within the window (D050).
	ServerCPUs *float64 `json:"server_cpu_s"`
	Responses  int      `json:"responses_in_window"`
}

// Env is what a run needs of the pod. On a pod it runs cmd/load and
// cmd/probe and reads /proc and /sys; tests give fakes.
type Env interface {
	// Load runs cmd/load once at rate with seed, writing into dir.
	Load(dir string, rate float64, seed uint64) (LoadSummary, error)
	// CPU runs the single-thread workload twice on each of the server's
	// vCPUs at once and returns both passes' times; the slowest of the
	// second is the probe's figure (D062).
	CPU() (probe.CPUReading, error)
	// Memory runs the pointer chase and returns the time of one step, in
	// nanoseconds.
	Memory() (float64, error)
	// Stall starts the stall probe; stop ends it and returns its record.
	Stall() (stop func() (probe.Stalls, error), err error)
	// Counters reads the server vCPUs' times, the cgroup's throttling and
	// swap.
	Counters() (probe.Counters, error)
	// Server reads the server's process.
	Server() (probe.Proc, error)
	// Machine reads the machine record.
	Machine() (probe.Machine, error)
	// Idle waits until the server uses less than 0.05 vCPU over 1 s, for
	// at most 60 s.
	Idle() (waited time.Duration, idle bool, err error)
}

// References are the round's references of the CPU and memory probes.
type References struct {
	CPU    time.Duration `json:"cpu_ns"`
	Memory float64       `json:"memory_ns_per_step"`
}

// Run is one run as the driver records it in the run's directory, beside
// cmd/load's files, as probe.json.
type Run struct {
	Dir        string        `json:"dir"`
	Config     string        `json:"config"`
	Rate       float64       `json:"rate"`
	Seed       uint64        `json:"seed"`
	Attempt    int           `json:"attempt"`
	IdleWait   time.Duration `json:"idle_wait_ns"`
	Idle       bool          `json:"idle"` // the server went idle within the wait
	CPUBefore  time.Duration `json:"cpu_before_ns"`
	CPUAfter   time.Duration `json:"cpu_after_ns"`
	MemBefore  float64       `json:"memory_before_ns"`
	MemAfter   float64       `json:"memory_after_ns"`
	Steal      float64       `json:"steal"`     // share of the server vCPUs' time, warm-up included
	Throttled  bool          `json:"throttled"` // nr_throttled rose
	Throttle   bool          `json:"throttle_counted"`
	Stalls     probe.Stalls  `json:"stalls"`
	Server     probe.Proc    `json:"server"`
	P50ms      *float64      `json:"p50_ms"`
	P99ms      *float64      `json:"p99_ms"`
	Overloaded bool          `json:"overloaded"`
	ServerCPUs *float64      `json:"server_cpu_s"`
	Responses  int           `json:"responses_in_window"`
	Invalid    []string      `json:"invalid"`
	Flags      []string      `json:"flags"`
	Meets      bool          `json:"meets"`

	// The CPU probes' readings: both passes on every vCPU, and the vCPUs'
	// clock and idle states (D062).
	CPUBeforeProbe probe.CPUReading `json:"cpu_before"`
	CPUAfterProbe  probe.CPUReading `json:"cpu_after"`
}

// Valid reports whether the run is valid.
func (r Run) Valid() bool { return len(r.Invalid) == 0 }

// Driver runs the runs of one round on one pod.
type Driver struct {
	Env     Env
	Ref     References
	SLO     time.Duration
	Machine probe.Machine // the round's record at its start
	// Ceiling is the round's ceiling, 0 for none: no run goes above it
	// (D048).
	Ceiling float64
	// Blocks: a throttled run voids its block (D046) instead of running
	// again.
	Blocks bool
	// AfterLoad, if set, runs as soon as cmd/load returns, before the
	// probes after the run: the working-set run counts its pages there.
	AfterLoad func() error
	first     map[string]probe.Proc // each configuration's server at its first run
	Runs      []Run                 // every run, in order
}

// ErrVoid is Measure's error when a run in a block voids the block:
// ErrThrottled or ErrFlagged.
var ErrVoid = errors.New("driver: the block is void")

// ErrThrottled is Measure's error in a block when a run's cgroup counts
// throttling. It wraps ErrVoid.
var ErrThrottled = fmt.Errorf("%w: a throttled run voids it", ErrVoid)

// ErrFlagged is Measure's error in a block when the run that counts is
// still flagged after its reruns: a run still flagged is left out of
// comparisons, and a block is one (D049, amendment of 2026-12-13). It
// wraps ErrVoid.
var ErrFlagged = fmt.Errorf("%w: a run still flagged after its reruns voids it", ErrVoid)

// Once runs one run of configuration cfg into dir and judges it.
func (d *Driver) Once(cfg, dir string, rate float64, seed uint64, attempt int) (Run, error) {
	r := Run{Dir: dir, Config: cfg, Rate: rate, Seed: seed, Attempt: attempt, Invalid: []string{}, Flags: []string{}}
	var err error
	if r.IdleWait, r.Idle, err = d.Env.Idle(); err != nil {
		return r, err
	}
	m0, err := d.Env.Machine()
	if err != nil {
		return r, err
	}
	s0, err := d.Env.Server()
	if err != nil {
		return r, err
	}
	if r.CPUBeforeProbe, err = d.Env.CPU(); err != nil {
		return r, err
	}
	r.CPUBefore = r.CPUBeforeProbe.Slowest
	if r.MemBefore, err = d.Env.Memory(); err != nil {
		return r, err
	}
	c0, err := d.Env.Counters()
	if err != nil {
		return r, err
	}
	stop, err := d.Env.Stall()
	if err != nil {
		return r, err
	}
	sum, loadErr := d.Env.Load(dir, rate, seed)
	stalls, stallErr := stop()
	if err := errors.Join(loadErr, stallErr); err != nil {
		return r, err
	}
	if d.AfterLoad != nil {
		if err := d.AfterLoad(); err != nil {
			return r, err
		}
	}
	r.Stalls = stalls
	c1, err := d.Env.Counters()
	if err != nil {
		return r, err
	}
	if r.CPUAfterProbe, err = d.Env.CPU(); err != nil {
		return r, err
	}
	r.CPUAfter = r.CPUAfterProbe.Slowest
	if r.MemAfter, err = d.Env.Memory(); err != nil {
		return r, err
	}
	s1, err := d.Env.Server()
	if err != nil {
		return r, err
	}
	m1, err := d.Env.Machine()
	if err != nil {
		return r, err
	}
	r.Server, r.P50ms, r.P99ms, r.Overloaded = s1, sum.P50ms, sum.P99ms, sum.Overloaded
	r.ServerCPUs, r.Responses = sum.ServerCPUs, sum.Responses
	r.Invalid = append(r.Invalid, sum.Invalid...)

	if d.first == nil {
		d.first = map[string]probe.Proc{}
	}
	if _, ok := d.first[cfg]; !ok {
		d.first[cfg] = s0
	}
	if f := d.first[cfg]; !f.Same(s0) || !f.Same(s1) {
		r.Invalid = append(r.Invalid, fmt.Sprintf("the server restarted: process %d started at %d, not %d started at %d", s1.PID, s1.Start, f.PID, f.Start))
	}
	if r.Throttle = c0.Throttle.Known && c1.Throttle.Known; r.Throttle {
		throttled, err := probe.Throttled(c0, c1)
		if err != nil {
			return r, err
		}
		if r.Throttled = throttled; r.Throttled {
			r.Invalid = append(r.Invalid, fmt.Sprintf("the cgroup was throttled %d times", c1.Throttle.Throttled-c0.Throttle.Throttled))
		}
	}
	// /proc/meminfo's swap may be the host's, so the rule reads the
	// server's own.
	if s1.VmSwapKB > 0 {
		r.Invalid = append(r.Invalid, fmt.Sprintf("the server has %d kB in swap", s1.VmSwapKB))
	}
	if !d.Machine.SameTopology(m0) || !d.Machine.SameTopology(m1) {
		r.Invalid = append(r.Invalid, "the CPU model or topology changed within the round")
	}
	cpus := make([]int, 0, len(c0.CPU))
	for c := range c0.CPU {
		cpus = append(cpus, c)
	}
	if r.Steal, err = probe.Steal(c0, c1, cpus); err != nil {
		return r, err
	}
	if r.Steal > probe.StealThreshold {
		r.Flags = append(r.Flags, fmt.Sprintf("steal %.2f%% of the server's vCPUs' time, above %.0f%%", 100*r.Steal, 100*probe.StealThreshold))
	}
	for _, v := range []time.Duration{r.CPUBefore, r.CPUAfter} {
		if probe.Flagged(float64(v), float64(d.Ref.CPU), probe.CPUThreshold) {
			r.Flags = append(r.Flags, fmt.Sprintf("the slowest server vCPU took %v, more than %.0f%% above the reference %v", v, 100*probe.CPUThreshold, d.Ref.CPU))
			break
		}
	}
	for _, v := range []float64{r.MemBefore, r.MemAfter} {
		if probe.Flagged(v, d.Ref.Memory, probe.MemoryThreshold) {
			r.Flags = append(r.Flags, fmt.Sprintf("memory latency %.1f ns, more than %.0f%% above the reference %.1f ns", v, 100*probe.MemoryThreshold, d.Ref.Memory))
			break
		}
	}
	r.Meets = r.Valid() && !r.Overloaded && r.P99ms != nil && *r.P99ms <= float64(d.SLO.Nanoseconds())/1e6
	d.Runs = append(d.Runs, r)
	return r, writeJSON(filepath.Join(dir, "probe.json"), r)
}

// Attempts is the most times a run is run: once and again at most twice.
const Attempts = 3

// Measured is what dir/<name>.json records of a measured run: the attempts
// run and the one that counts.
type Measured struct {
	Attempts int  `json:"attempts"`
	Counted  int  `json:"counted_attempt"` // 0 when every attempt was invalid
	Flagged  bool `json:"flagged"`         // the run that counts is still flagged
	Meets    bool `json:"meets"`
	Void     bool `json:"voids_block"`
}

// Flagged reports whether the run is valid and flagged.
func (r Run) Flagged() bool { return r.Valid() && len(r.Flags) > 0 }

// Measure runs a run of cfg at rate as the protocol does (D049, amendment
// of 2026-12-13). The attempts stop at the first that is valid and not
// flagged, or at an overloaded one, which misses its SLO and is not run
// again; an invalid or flagged run is run again, at most twice. When all
// three attempts are invalid, the run is left out and misses, and the last
// is returned. Otherwise the run that counts is the last valid attempt,
// flagged, which keeps its numbers and meets the SLO or not by its p99. In
// blocks a throttled run returns ErrVoid, and a run that counts flagged
// ErrFlagged. Each attempt runs in dir/<name>-<attempt>, and dir/<name>.json
// records which counts.
func (d *Driver) Measure(cfg, dir, name string, rate float64, seed uint64) (Run, error) {
	var r Run
	var valid *Run
	rec := Measured{}
	done := func(r Run, err error) (Run, error) {
		rec.Meets = r.Meets
		if werr := writeJSON(filepath.Join(dir, name+".json"), rec); werr != nil && err == nil {
			err = werr
		}
		return r, err
	}
	for a := 1; a <= Attempts; a++ {
		sub := filepath.Join(dir, fmt.Sprintf("%s-%d", name, a))
		if err := os.MkdirAll(sub, 0o755); err != nil {
			return r, err
		}
		var err error
		if r, err = d.Once(cfg, sub, rate, seed, a); err != nil {
			return r, err
		}
		rec.Attempts = a
		switch {
		case d.Blocks && r.Throttled:
			rec.Void = true
			return done(r, ErrThrottled)
		case r.Overloaded:
			r.Meets = false
			rec.Counted = a
			return done(r, nil)
		case r.Valid() && len(r.Flags) == 0:
			rec.Counted = a
			return done(r, nil)
		case r.Valid():
			v := r
			valid = &v
			rec.Counted = a
		}
	}
	if valid == nil {
		return done(r, nil)
	}
	rec.Flagged = true
	if d.Blocks {
		rec.Void = true
		return done(*valid, ErrFlagged)
	}
	return done(*valid, nil)
}

// Capacity runs the capacity search of cfg from cest up to the ceiling,
// each run through Measure in dir. A capacity is flagged when any of the
// three runs that confirm it, the last three of the search, counts
// flagged (D049, amendment of 2026-12-13); it comes with the highest rate
// run below it that missed the SLO, 0 if none did (D062).
func (d *Driver) Capacity(cfg, dir string, cest, ceiling float64) (capacity float64, reason string, missed float64, flagged bool, err error) {
	type call struct {
		rate    float64
		flagged bool
	}
	var calls []call
	meets := func(rate float64, rep int) bool {
		if err != nil {
			return false
		}
		var r Run
		r, err = d.Measure(cfg, dir, fmt.Sprintf("run-%03d", len(calls)+1), rate, uint64(rep))
		calls = append(calls, call{rate, r.Flagged()})
		return err == nil && r.Meets
	}
	capacity, reason, missed = Capacity(cest, ceiling, meets)
	if err != nil || capacity == 0 {
		return capacity, reason, missed, false, err
	}
	if len(calls) < 3 {
		return 0, "", 0, false, fmt.Errorf("driver: capacity %v of %s confirmed by %d runs", capacity, cfg, len(calls))
	}
	for _, c := range calls[len(calls)-3:] {
		if c.rate != capacity {
			return 0, "", 0, false, fmt.Errorf("driver: capacity %v of %s, but a confirming run at %v", capacity, cfg, c.rate)
		}
		flagged = flagged || c.flagged
	}
	return capacity, reason, missed, flagged, nil
}

// CalibrationFactor is the calibration run's rate as a factor of C_inproc
// (D050).
const CalibrationFactor = 0.05

// CalibrationNoCEst is the reason given with no capacity when the
// calibration run gives no C_est (D050, Limits; D062).
const CalibrationNoCEst = "the calibration run gave no C_est: no response with status 200 or no CPU time in its window"

// Calibration is what round.json records of a configuration's calibration
// run (D050).
type Calibration struct {
	Rate       float64 `json:"rate"`
	CPUSeconds float64 `json:"cpu_s"`     // the server's CPU time over the window
	Responses  int     `json:"responses"` // the 200s that arrived within it
	Meets      bool    `json:"meets"`
	Flagged    bool    `json:"flagged"` // the run that counts is flagged
	Dir        string  `json:"dir"`
}

// Calibrate runs cfg's calibration run at rate, CalibrationFactor times
// C_inproc held to the round's ceiling, through Measure as dir/calibration,
// and returns it with C_est, vcpus over the server's CPU time per response
// of the attempt that counts, or of the last attempt when all three are
// invalid. A window without a response with status 200 or without CPU
// time counted misses the SLO and gives no C_est, 0.
func (d *Driver) Calibrate(cfg, dir string, rate float64, vcpus int) (Calibration, float64, error) {
	r, err := d.Measure(cfg, dir, "calibration", rate, 1)
	c := Calibration{Rate: rate, Responses: r.Responses, Meets: r.Meets, Flagged: r.Flagged(), Dir: r.Dir}
	if r.ServerCPUs != nil {
		c.CPUSeconds = *r.ServerCPUs
	}
	if err != nil {
		return c, 0, err
	}
	if r.ServerCPUs == nil {
		return c, 0, fmt.Errorf("driver: the calibration run of %s counted no CPU time of the server", cfg)
	}
	if c.CPUSeconds <= 0 || c.Responses == 0 {
		// Nothing to divide: the run missed its SLO, and the
		// configuration has no C_est (D050, Limits).
		c.Meets = false
		return c, 0, nil
	}
	return c, CEst(vcpus, c.CPUSeconds, c.Responses), nil
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}
