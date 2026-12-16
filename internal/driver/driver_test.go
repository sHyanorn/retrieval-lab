package driver

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/probe"
)

// fake is a pod whose probes read what the test sets. Each run advances
// the server vCPUs' times by 1,000 ticks, steal by steal of them.
type fake struct {
	t         *testing.T
	runs      int
	p99       func(rate float64) float64 // ms
	overload  func(rate float64) bool
	invalid   func(run int) []string // cmd/load's reasons for the n-th run, from 1
	start     uint64                 // the server's start time
	steal     uint64
	stealAt   func(rate float64) bool // a run at the rate steals 1.1% of the time
	stolen    uint64
	throttle  uint64
	swap      int64
	model     string
	cpus      []int                                  // the machine's vCPUs
	siblings  map[int]string                         // their SMT siblings
	cpu       func(run int) (time.Duration, float64) // the CPU and memory probes' figures
	loadDirs  []string
	cpuTicks  uint64
	throttles bool // the cgroup counts throttling
	vmSwap    int64
	// perResponse is the server's CPU seconds per response: a run at rate
	// serves rate × 60 responses in its window, 0 when perResponse is 0.
	perResponse float64
	rates       []float64             // every run's rate, in order
	cpuAt       func(run int) float64 // perResponse of the n-th run, from 1, when set
	cur         string                // the configuration a block's Use names
	trace       []string              // every run's configuration, in order
	seeds       []uint64              // every run's seed, in order
}

func newFake(t *testing.T) *fake {
	return &fake{t: t, p99: func(float64) float64 { return 5 }, overload: func(float64) bool { return false },
		invalid: func(int) []string { return nil }, start: 100, model: "M", throttles: true,
		cpu: func(int) (time.Duration, float64) { return 100 * time.Millisecond, 100 }}
}

func (f *fake) Load(dir string, rate float64, seed uint64) (LoadSummary, error) {
	f.runs++
	f.loadDirs = append(f.loadDirs, dir)
	f.cpuTicks += 1000
	if f.stealAt != nil && f.stealAt(rate) {
		f.stolen += 11
	}
	f.rates = append(f.rates, rate)
	f.trace = append(f.trace, f.cur)
	f.seeds = append(f.seeds, seed)
	p := f.p99(rate)
	n := int(math.Round(rate * 60))
	per := f.perResponse
	if f.cpuAt != nil {
		per = f.cpuAt(f.runs)
	}
	cpu := float64(n) * per
	return LoadSummary{Rate: rate, P99ms: &p, Overloaded: f.overload(rate), Invalid: f.invalid(f.runs), ServerCPUs: &cpu, Responses: n}, nil
}

// CPU gives the first pass 20% slower than the second, whose slowest is
// the figure: a flag from the first pass would show in TestOnce.
func (f *fake) CPU() (probe.CPUReading, error) {
	c, _ := f.cpu(f.runs)
	return probe.CPUReading{CPUs: []int{0, 1}, First: []time.Duration{c * 12 / 10, c}, Second: []time.Duration{c, c * 9 / 10}, Slowest: c}, nil
}
func (f *fake) Memory() (float64, error) { _, m := f.cpu(f.runs); return m, nil }
func (f *fake) Stall() (func() (probe.Stalls, error), error) {
	return func() (probe.Stalls, error) { return probe.Stalls{Sleeps: 1}, nil }, nil
}

func (f *fake) Counters() (probe.Counters, error) {
	st := f.steal*uint64(f.runs) + f.stolen
	return probe.Counters{CPU: map[int]probe.CPUTime{0: {Total: f.cpuTicks, Steal: st}},
		Throttle: probe.Throttle{Known: f.throttles, Throttled: f.throttle * uint64(f.runs)}, SwapUsedKB: f.swap * int64(f.runs)}, nil
}
func (f *fake) Server() (probe.Proc, error) {
	return probe.Proc{PID: 7, Start: f.start, VmSwapKB: f.vmSwap}, nil
}
func (f *fake) Machine() (probe.Machine, error) {
	cpus := f.cpus
	if cpus == nil {
		cpus = []int{0}
	}
	return probe.Machine{CPUModel: f.model, CPUs: cpus, Siblings: f.siblings}, nil
}
func (f *fake) Idle() (time.Duration, bool, error) { return time.Second, true, nil }

func newDriver(f *fake) *Driver {
	m, err := f.Machine()
	if err != nil {
		f.t.Fatal(err)
	}
	return &Driver{Env: f, Ref: References{100 * time.Millisecond, 100}, SLO: 10 * time.Millisecond, Machine: m}
}

func TestOnce(t *testing.T) {
	for name, tc := range map[string]struct {
		set             func(*fake)
		invalid, flag   string
		meets, override bool
	}{
		"clean":               {set: func(*fake) {}, meets: true},
		"slow":                {set: func(f *fake) { f.p99 = func(float64) float64 { return 11 } }},
		"load":                {set: func(f *fake) { f.invalid = func(int) []string { return []string{"lag"} } }, invalid: "lag"},
		"throttled":           {set: func(f *fake) { f.throttle = 1 }, invalid: "throttled"},
		"host swap":           {set: func(f *fake) { f.swap = 4 }, meets: true},
		"swap":                {set: func(f *fake) { f.vmSwap = 4 }, invalid: "swap"},
		"topology":            {set: func(f *fake) { f.model = "N" }, invalid: "topology"},
		"vcpus":               {set: func(f *fake) { f.cpus = []int{1} }, invalid: "topology"},
		"siblings":            {set: func(f *fake) { f.siblings = map[int]string{0: "0,1"} }, invalid: "topology"},
		"steal":               {set: func(f *fake) { f.steal = 11 }, flag: "steal 1.10%", meets: true},
		"no steal flag at 1%": {set: func(f *fake) { f.steal = 10 }, meets: true},
		"cpu": {set: func(f *fake) {
			f.cpu = func(run int) (time.Duration, float64) {
				if run == 1 {
					return 111 * time.Millisecond, 100
				}
				return 100 * time.Millisecond, 100
			}
		}, flag: "slowest server vCPU", meets: true},
		"memory": {set: func(f *fake) {
			f.cpu = func(int) (time.Duration, float64) { return 100 * time.Millisecond, 116 }
		}, flag: "memory latency", meets: true},
	} {
		f := newFake(t)
		d := newDriver(f)
		tc.set(f)
		r, err := d.Once("A", t.TempDir(), 100, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(r.Invalid, "; "); (tc.invalid == "") != (got == "") || !strings.Contains(got, tc.invalid) {
			t.Errorf("%s: invalid %q", name, got)
		}
		if got := strings.Join(r.Flags, "; "); (tc.flag == "") != (got == "") || !strings.Contains(got, tc.flag) {
			t.Errorf("%s: flags %q", name, got)
		}
		if r.Meets != tc.meets {
			t.Errorf("%s: meets %v", name, r.Meets)
		}
		var rec Run
		if b, err := os.ReadFile(filepath.Join(r.Dir, "probe.json")); err != nil || json.Unmarshal(b, &rec) != nil {
			t.Errorf("%s: probe.json %v", name, err)
		} else if len(rec.CPUBeforeProbe.First) != 2 || len(rec.CPUAfterProbe.Second) != 2 || rec.CPUBefore != rec.CPUBeforeProbe.Slowest || rec.CPUAfter != rec.CPUAfterProbe.Slowest {
			t.Errorf("%s: probe.json's CPU readings %+v %+v", name, rec.CPUBeforeProbe, rec.CPUAfterProbe)
		}
	}
}

func TestRestart(t *testing.T) {
	f := newFake(t)
	d := newDriver(f)
	if r, err := d.Once("A", t.TempDir(), 100, 1, 1); err != nil || !r.Valid() {
		t.Fatalf("%+v %v", r, err)
	}
	if r, err := d.Once("B", t.TempDir(), 100, 1, 1); err != nil || !r.Valid() {
		t.Fatalf("another configuration's first run: %+v %v", r, err)
	}
	f.start = 200
	if r, err := d.Once("B", t.TempDir(), 100, 1, 1); err != nil || r.Valid() || !strings.Contains(r.Invalid[0], "restarted") {
		t.Fatalf("restart not seen: %+v %v", r, err)
	}
}

func TestMeasure(t *testing.T) {
	// Invalid twice, then valid: three attempts, the last kept.
	f := newFake(t)
	f.invalid = func(n int) []string {
		if n < 3 {
			return []string{"lag"}
		}
		return nil
	}
	d := newDriver(f)
	r, err := d.Measure("A", t.TempDir(), "run-001", 100, 1)
	if err != nil || r.Attempt != 3 || !r.Meets || f.runs != 3 || !strings.HasSuffix(f.loadDirs[2], "run-001-3") {
		t.Fatalf("%+v %v runs %d", r, err, f.runs)
	}
	// Invalid three times: left out, a miss.
	f = newFake(t)
	f.invalid = func(int) []string { return []string{"lag"} }
	d = newDriver(f)
	if r, err = d.Measure("A", t.TempDir(), "x", 100, 1); err != nil || r.Meets || f.runs != 3 {
		t.Fatalf("invalid thrice: %+v %v", r, err)
	}
	// Flagged three times: the numbers are kept, marked.
	f = newFake(t)
	f.steal = 50
	d = newDriver(f)
	if r, err = d.Measure("A", t.TempDir(), "x", 100, 1); err != nil || !r.Meets || len(r.Flags) == 0 || f.runs != 3 {
		t.Fatalf("flagged thrice: %+v %v", r, err)
	}
	// Overloaded and invalid: a miss, not run again.
	f = newFake(t)
	f.overload = func(float64) bool { return true }
	f.invalid = func(int) []string { return []string{"lag"} }
	d = newDriver(f)
	if r, err = d.Measure("A", t.TempDir(), "x", 100, 1); err != nil || r.Meets || f.runs != 1 {
		t.Fatalf("overloaded: %+v %v runs %d", r, err, f.runs)
	}
	// In blocks a throttled run voids the block.
	f = newFake(t)
	f.throttle = 1
	d = newDriver(f)
	d.Blocks = true
	if _, err = d.Measure("A", t.TempDir(), "x", 100, 1); !errors.Is(err, ErrVoid) || f.runs != 1 {
		t.Fatalf("throttled in a block: %v runs %d", err, f.runs)
	}
}

// measured reads the record Measure writes of run name in dir.
func measured(t *testing.T, dir, name string) Measured {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var m Measured
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

// TestMeasureCounts tests which attempt counts (D049, amendment of
// 2026-12-13), each case of the amendment's (a) to (e).
func TestMeasureCounts(t *testing.T) {
	// flagBefore flags the attempts whose probes before the run read high
	// memory latency: the n-th attempt's before-probe sees run n-1.
	flagBefore := func(f *fake, attempts ...int) {
		f.cpu = func(run int) (time.Duration, float64) {
			if slices.Contains(attempts, run+1) {
				return 100 * time.Millisecond, 116
			}
			return 100 * time.Millisecond, 100
		}
	}
	invalidAt := func(f *fake, attempts ...int) {
		f.invalid = func(n int) []string {
			if slices.Contains(attempts, n) {
				return []string{"lag"}
			}
			return nil
		}
	}
	for name, tc := range map[string]struct {
		set      func(*fake)
		blocks   bool
		runs     int  // attempts run
		counted  int  // the attempt returned
		flagged  bool // it counts flagged
		meets    bool
		void     bool // ErrFlagged in a block
		recCount int  // the record's counted attempt
	}{
		// (a) The attempts stop at the first valid, unflagged one.
		"(a) flagged, clean": {set: func(f *fake) { flagBefore(f, 1) }, runs: 2, counted: 2, meets: true, recCount: 2},
		"(a) invalid, clean": {set: func(f *fake) { invalidAt(f, 1) }, runs: 2, counted: 2, meets: true, recCount: 2},
		"(a) flagged, overloaded": {set: func(f *fake) {
			flagBefore(f, 1)
			f.overload = func(float64) bool { return f.runs >= 2 }
		}, runs: 2, counted: 2, recCount: 2},
		// (b) Invalid three times: left out, a miss.
		"(b) invalid thrice": {set: func(f *fake) { invalidAt(f, 1, 2, 3) }, runs: 3, counted: 3},
		// (c) Otherwise the last valid attempt counts, flagged, on its p99.
		"(c) flagged, invalid, invalid": {set: func(f *fake) { flagBefore(f, 1); invalidAt(f, 2, 3) }, runs: 3, counted: 1, flagged: true, meets: true, recCount: 1},
		"(c) flagged, flagged, invalid": {set: func(f *fake) { flagBefore(f, 1, 2); invalidAt(f, 3) }, runs: 3, counted: 2, flagged: true, meets: true, recCount: 2},
		"(c) invalid, flagged, invalid": {set: func(f *fake) { flagBefore(f, 2); invalidAt(f, 1, 3) }, runs: 3, counted: 2, flagged: true, meets: true, recCount: 2},
		"(c) flagged thrice, slow": {set: func(f *fake) {
			flagBefore(f, 1, 2, 3)
			f.p99 = func(float64) float64 { return 11 }
		}, runs: 3, counted: 3, flagged: true, recCount: 3},
		// (e) In a block a run that counts flagged voids the block.
		"(e) flagged thrice in a block":            {set: func(f *fake) { flagBefore(f, 1, 2, 3) }, blocks: true, runs: 3, counted: 3, flagged: true, meets: true, void: true, recCount: 3},
		"(e) flagged, invalid, invalid in a block": {set: func(f *fake) { flagBefore(f, 1); invalidAt(f, 2, 3) }, blocks: true, runs: 3, counted: 1, flagged: true, meets: true, void: true, recCount: 1},
		"(e) flagged, clean in a block":            {set: func(f *fake) { flagBefore(f, 1) }, blocks: true, runs: 2, counted: 2, meets: true, recCount: 2},
	} {
		f := newFake(t)
		tc.set(f)
		d := newDriver(f)
		d.Blocks = tc.blocks
		dir := t.TempDir()
		r, err := d.Measure("A", dir, "x", 100, 1)
		if tc.void != errors.Is(err, ErrFlagged) || (err != nil && !tc.void) || (tc.void && !errors.Is(err, ErrVoid)) {
			t.Errorf("%s: error %v", name, err)
		}
		if f.runs != tc.runs || r.Attempt != tc.counted || r.Flagged() != tc.flagged || r.Meets != tc.meets {
			t.Errorf("%s: %d runs, attempt %d, flagged %v, meets %v", name, f.runs, r.Attempt, r.Flagged(), r.Meets)
		}
		m := measured(t, dir, "x")
		if m != (Measured{Attempts: tc.runs, Counted: tc.recCount, Flagged: tc.flagged, Meets: tc.meets, Void: tc.void}) {
			t.Errorf("%s: record %+v", name, m)
		}
	}
	// A block whose run counts flagged runs again, as a void one does.
	tries := 0
	if ok, n, err := Block([]string{"A"}, 1, 1, func(string, int) error { tries++; return ErrFlagged }); ok || n != 3 || err != nil || tries != 3 {
		t.Errorf("a flagged block: held %v after %d tries (%v)", ok, n, err)
	}
}

// TestCapacityFlagged tests (d): a capacity is flagged when a run that
// confirms it counts flagged, and only then.
func TestCapacityFlagged(t *testing.T) {
	want, _, _ := Capacity(100, 0, func(r float64, _ int) bool { return r <= 230 })
	for name, tc := range map[string]struct {
		stealAt func(float64) bool
		flagged bool
	}{
		"none":              {nil, false},
		"at the capacity":   {func(r float64) bool { return r == want }, true},
		"below it":          {func(r float64) bool { return r == 40 }, false},
		"above it, flagged": {func(r float64) bool { return r > want }, false},
	} {
		f := newFake(t)
		f.p99 = func(r float64) float64 {
			if r <= 230 {
				return 5
			}
			return 20
		}
		f.stealAt = tc.stealAt
		d := newDriver(f)
		c, _, _, flagged, err := d.Capacity("A", t.TempDir(), 100, 0)
		if err != nil || c != want || flagged != tc.flagged {
			t.Errorf("%s: capacity %v flagged %v (%v), want %v flagged %v", name, c, flagged, err, want, tc.flagged)
		}
	}
	// At least the ceiling, its three runs there flagged.
	f := newFake(t)
	f.stealAt = func(r float64) bool { return r == 150 }
	d := newDriver(f)
	c, reason, _, flagged, err := d.Capacity("A", t.TempDir(), 100, 150)
	if err != nil || c != 150 || reason != AtLeastCeiling || !flagged {
		t.Errorf("at the ceiling: %v %q flagged %v (%v)", c, reason, flagged, err)
	}
}

func TestDriverCapacity(t *testing.T) {
	// p99 within the SLO up to 230 per second, overloaded above 300.
	f := newFake(t)
	f.p99 = func(r float64) float64 {
		if r <= 230 {
			return 5
		}
		return 20
	}
	f.overload = func(r float64) bool { return r > 300 }
	d := newDriver(f)
	c, reason, _, _, err := d.Capacity("A", t.TempDir(), 100, 0)
	want, _, _ := Capacity(100, 0, func(r float64, _ int) bool { return r <= 230 })
	if err != nil || reason != "" || c != want {
		t.Fatalf("capacity %v (%q, %v), want %v", c, reason, err, want)
	}
}

func TestRound(t *testing.T) {
	if r, err := CommonRates([]float64{0, 400, 300}, []float64{100, 500, 450}); err != nil || r != [2]float64{150, 240} {
		t.Errorf("common rates %v %v", r, err)
	}
	if r, err := CommonRates([]float64{0, 0}, []float64{100, 80}); err != nil || r != [2]float64{40, 64} {
		t.Errorf("common rates without capacities %v", r)
	}
	if got := Interleaved([]string{"A", "B", "C"}); strings.Join(got, "") != "ABCABCABC" {
		t.Errorf("interleaved %v", got)
	}
	cfgs := []string{"A", "B", "C", "D", "E"}
	o1, o2 := BlockOrder(cfgs, 9, 1), BlockOrder(cfgs, 9, 2)
	if !slices.Equal(o1, BlockOrder(cfgs, 9, 1)) || slices.Equal(o1, o2) || !slices.Equal(slices.Sorted(slices.Values(o1)), cfgs) {
		t.Errorf("block orders %v %v", o1, o2)
	}
	if math.Abs(CInProc(8, 2*time.Millisecond)-4000) > 1e-9 || math.Abs(CEst(8, 30, 6000)-1600) > 1e-9 {
		t.Error("C_inproc or C_est")
	}
	// A block void twice, then whole.
	tries := map[int]int{}
	ok, n, err := Block(cfgs, 9, 1, func(cfg string, try int) error {
		tries[try]++
		if try < 3 && cfg == o1[2] {
			return ErrVoid
		}
		return nil
	})
	if !ok || n != 3 || err != nil || tries[1] != 3 || tries[3] != 5 {
		t.Errorf("block: %v %d %v %v", ok, n, err, tries)
	}
	if ok, _, err := Block(cfgs, 9, 1, func(string, int) error { return ErrVoid }); err != nil || ok {
		t.Error("a block void three times held")
	}
}

func TestReference(t *testing.T) {
	// Reference calls CPU, then Memory, three times a set: the fake's n-th
	// call returns the n-th pair, of which CPU keeps the first and Memory
	// the second. The medians differ from the first, the last and the
	// mean. A set that is not steady is taken again, at most twice, and
	// the references are the last set's medians (D062).
	steadyC, steadyM := []time.Duration{104, 100, 101}, []float64{90, 96, 93}
	for name, tc := range map[string]struct {
		cpu     []time.Duration
		mem     []float64
		ref     References
		steady  []bool
		comment string
	}{
		"steady":          {steadyC, steadyM, References{101, 93}, []bool{true}, ""},
		"mem 7.5%":        {steadyC, []float64{86.1, 99.9, 93}, References{101, 93}, []bool{true}, "memory's half threshold"},
		"cpu off once":    {append([]time.Duration{130, 100, 110}, steadyC...), append([]float64{90, 96, 93}, steadyM...), References{101, 93}, []bool{false, true}, "a run 18% above, then steady"},
		"mem off once":    {append([]time.Duration{104, 100, 101}, steadyC...), append([]float64{80, 96, 93}, steadyM...), References{101, 93}, []bool{false, true}, "a run 14% below, then steady"},
		"off twice":       {append([]time.Duration{130, 100, 110, 104, 100, 120}, steadyC...), append([]float64{90, 96, 93, 90, 96, 93}, steadyM...), References{101, 93}, []bool{false, false, true}, ""},
		"off three times": {[]time.Duration{130, 100, 110, 104, 100, 120, 120, 100, 110}, []float64{90, 96, 93, 90, 96, 93, 90, 96, 93}, References{110, 93}, []bool{false, false, false}, "the last set's medians"},
	} {
		f := newFake(t)
		n := 0
		f.cpu = func(int) (time.Duration, float64) {
			i := n / 2
			n++
			return tc.cpu[i] * time.Millisecond, tc.mem[i]
		}
		ref, sets, err := Reference(f)
		want := References{tc.ref.CPU * time.Millisecond, tc.ref.Memory}
		var steady []bool
		for _, s := range sets {
			steady = append(steady, s.Steady)
		}
		if err != nil || ref != want || !slices.Equal(steady, tc.steady) || n != 6*len(tc.steady) {
			t.Errorf("%s (%s): %+v %v (%v) after %d probe runs, want %+v %v", name, tc.comment, ref, steady, err, n, want, tc.steady)
			continue
		}
		last := sets[len(sets)-1]
		k := 3 * (len(sets) - 1)
		if len(last.CPU) != 3 || last.CPUns[0] != tc.cpu[k]*time.Millisecond || last.CPU[0].Slowest != last.CPUns[0] || len(last.CPU[0].First) != 2 || last.Memory[2] != tc.mem[k+2] {
			t.Errorf("%s: last set %+v", name, last)
		}
	}
}

func TestWorkingSet(t *testing.T) {
	// fadvise drops nothing on tmpfs: there the files go under the
	// package's directory, on the disk.
	dir := t.TempDir()
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		t.Fatal(err)
	}
	if st.Type == 0x01021994 { // TMPFS_MAGIC
		var err error
		if dir, err = os.MkdirTemp(".", "workingset"); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { os.RemoveAll(dir) }) //nolint:errcheck // a test's scratch
	}
	if err := os.MkdirAll(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"a", "sub/b"} {
		// Written and synced, so the pages are clean and can be dropped.
		f, err := os.Create(filepath.Join(dir, p))
		if err != nil {
			t.Fatal(err)
		}
		_, err = f.Write(make([]byte, 3*os.Getpagesize()+1))
		if err = errors.Join(err, f.Sync(), f.Close()); err != nil {
			t.Fatal(err)
		}
	}
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(dir, link); err != nil {
		t.Fatal(err)
	}
	files, err := Files(link)
	if err != nil || len(files) != 2 {
		t.Fatalf("%v %v", files, err)
	}
	if _, err := Files(t.TempDir()); err == nil {
		t.Fatal("an empty root gave no error")
	}
	res, total, err := Resident(files)
	if err != nil || total != 8 || res != 8 {
		t.Fatalf("before the drop: resident %d of %d (%v)", res, total, err)
	}
	if err := DropCache(files); err != nil {
		t.Fatal(err)
	}
	if res, total, err = Resident(files); err != nil || total != 8 || res != 0 {
		t.Fatalf("after the drop: resident %d of %d (%v)", res, total, err)
	}
	for _, p := range files {
		if _, err := os.ReadFile(p); err != nil {
			t.Fatal(err)
		}
	}
	if res, total, err = Resident(files); err != nil || total != 8 || res != 8 {
		t.Fatalf("after reading: resident %d of %d (%v)", res, total, err)
	}
}

// TestCalibration: C_inproc 8,000 per second (1 ms in process on 8
// vCPUs), served at 5 ms of CPU time per response, so C_est is 1,600. The
// calibration run runs at 400 per second, and the search's first rates are
// 0.4 and 0.6 times 1,600; from C_inproc they would be 3,200 and 4,800.
func TestCalibration(t *testing.T) {
	f := newFake(t)
	f.perResponse = 0.005
	f.p99 = func(r float64) float64 {
		if r <= 1000 {
			return 5
		}
		return 20
	}
	d := newDriver(f)
	o := &Outcome{Name: "A", CInProc: CInProc(8, time.Millisecond)}
	dir := t.TempDir()
	if err := d.Calibrated(o, dir, 8); err != nil {
		t.Fatal(err)
	}
	if c := o.Calibration; c.Rate != 400 || c.Responses != 24000 || math.Abs(c.CPUSeconds-120) > 1e-9 || !c.Meets || math.Abs(o.CEst-1600) > 1e-9 {
		t.Fatalf("calibration %+v, C_est %v", *o.Calibration, o.CEst)
	}
	if err := d.Search(o, dir); err != nil {
		t.Fatal(err)
	}
	if len(f.rates) < 3 || f.rates[0] != 400 || math.Abs(f.rates[1]-640) > 1e-9 || math.Abs(f.rates[2]-960) > 1e-9 {
		t.Fatalf("rates %v, want 400, then 640 and 960", f.rates)
	}
	want, _, _ := Capacity(1600, 0, func(r float64, _ int) bool { return r <= 1000 })
	if o.Capacity != want || o.Reason != "" {
		t.Fatalf("capacity %v (%q), want %v", o.Capacity, o.Reason, want)
	}
	if _, err := os.Stat(filepath.Join(dir, "calibration.json")); err != nil {
		t.Fatal(err)
	}

	// The ceiling holds the calibration rate too.
	f = newFake(t)
	f.perResponse = 0.005
	d = newDriver(f)
	d.Ceiling = 300
	o = &Outcome{Name: "A", CInProc: 8000}
	if err := d.Calibrated(o, t.TempDir(), 8); err != nil || f.rates[0] != 300 {
		t.Fatalf("calibration under a ceiling of 300: %v, rates %v", err, f.rates)
	}
}

// TestCalibrationMisses: a configuration that misses its SLO at the
// calibration rate and has a C_est runs its capacity search (D062): here
// p99 falls with the rate, missing the SLO up to 640 per second and
// meeting it above, so the search finds no rate that misses above 640 up
// to 3 times C_est; with a ceiling its capacity is at least the ceiling,
// with 640 as the highest rate below it that missed. One whose p99 in
// process exceeds its SLO still runs its four rates, from the calibrated
// C_est.
func TestCalibrationMisses(t *testing.T) {
	f := newFake(t)
	f.perResponse = 0.005
	f.p99 = func(r float64) float64 {
		if r <= 640 {
			return 20
		}
		return 5
	}
	d := newDriver(f)
	o := &Outcome{Name: "A", CInProc: 8000}
	dir := t.TempDir()
	if err := d.Calibrated(o, dir, 8); err != nil {
		t.Fatal(err)
	}
	if o.Calibration.Meets || o.CEst != 1600 {
		t.Fatalf("calibration %+v, C_est %v", *o.Calibration, o.CEst)
	}
	if err := d.Search(o, dir); err != nil {
		t.Fatal(err)
	}
	if o.Capacity != 0 || o.Reason != "no rate up to 3 times the estimate misses the SLO above the lowest that met it" || o.MissedBelow != 0 {
		t.Fatalf("capacity %v (%q), missed at %v", o.Capacity, o.Reason, o.MissedBelow)
	}
	if f.rates[1] != 640 || slices.Min(f.rates[1:]) != 640 {
		t.Fatalf("rates %v: want 640 first and none lower", f.rates)
	}
	// The calibration run alone missed below the capacity: it is the rate
	// beside it.
	f.rates, f.runs = nil, 0
	f.p99 = func(r float64) float64 {
		if r < 640 || r > 960 {
			return 20
		}
		return 5
	}
	d = newDriver(f)
	o = &Outcome{Name: "A", CInProc: 8000}
	if err := d.Calibrated(o, dir, 8); err != nil {
		t.Fatal(err)
	}
	if err := d.Search(o, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	if o.Calibration.Rate != 400 || o.Calibration.Meets || o.Capacity != 960 || o.MissedBelow != 400 {
		t.Fatalf("calibration at %v meets %v, capacity %v, missed at %v; want 400, false, 960, 400", o.Calibration.Rate, o.Calibration.Meets, o.Capacity, o.MissedBelow)
	}
	f.p99 = func(r float64) float64 {
		if r <= 640 {
			return 20
		}
		return 5
	}
	// With a ceiling of 2,000, the capacity is at least the ceiling and
	// comes with the rate that missed.
	f.rates, f.runs = nil, 0
	d = newDriver(f)
	d.Ceiling = 2000
	o = &Outcome{Name: "A", CInProc: 8000}
	if err := d.Calibrated(o, t.TempDir(), 8); err != nil {
		t.Fatal(err)
	}
	if err := d.Search(o, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	if o.Capacity != 2000 || !o.AtLeast || o.MissedBelow != 640 {
		t.Fatalf("capacity %v at least %v, missed at %v; want 2000, true, 640", o.Capacity, o.AtLeast, o.MissedBelow)
	}

	o = &Outcome{Name: "B", CInProc: 8000, InProcess: true}
	f.rates = nil
	if err := d.Calibrated(o, t.TempDir(), 8); err != nil {
		t.Fatal(err)
	}
	if err := d.Search(o, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	want := []float64{400, 640, 960, 1280, 1600}
	if len(f.rates) != len(want) || o.Reason != InProcessReason {
		t.Fatalf("rates %v (%q), want %v", f.rates, o.Reason, want)
	}
	for i := range want {
		if math.Abs(f.rates[i]-want[i]) > 1e-9 {
			t.Fatalf("rates %v, want %v", f.rates, want)
		}
	}
}

// TestCEstFrom: a comparator takes another configuration's C_est and runs
// no calibration run; a configuration with neither is refused, and so is
// a calibration run that served nothing.
func TestCEstFrom(t *testing.T) {
	f := newFake(t)
	d := newDriver(f)
	o := &Outcome{Name: "Q", CEstFrom: "A", CEst: 1000}
	if err := d.Search(o, t.TempDir()); err != nil || f.rates[0] != 400 {
		t.Fatalf("rates %v (%v), want 400 first", f.rates, err)
	}
	// Qdrant goes through the same search (D062): missing its SLO at 0.4
	// times the estimate and meeting it from 0.6 to 1.3, it has a
	// capacity, given with the rate that missed below it.
	f = newFake(t)
	f.p99 = func(r float64) float64 {
		if r >= 600 && r <= 1300 {
			return 5
		}
		return 20
	}
	d = newDriver(f)
	q := &Outcome{Name: "Q", CEstFrom: "A", CEst: 1000}
	if err := d.Search(q, t.TempDir()); err != nil || q.Capacity != 1300 || q.MissedBelow != 400 || slices.Min(f.rates) != 400 {
		t.Fatalf("comparator: capacity %v, missed at %v, rates %v (%v)", q.Capacity, q.MissedBelow, f.rates, err)
	}
	if err := d.Calibrated(&Outcome{Name: "Q", CEstFrom: "A", CEst: 1000}, t.TempDir(), 8); err == nil {
		t.Error("a calibration run for a configuration with C_est from another")
	}
	if err := d.Search(&Outcome{Name: "X", CEst: 1000}, t.TempDir()); err == nil {
		t.Error("a search without a calibration run or C_est from another")
	}
}

// TestCalibrationNoResponse: a calibration run without a 200 in its window
// misses its SLO and gives no C_est; the configuration gets no capacity
// and no further run, even with a p99 in process above its SLO; a
// comparator of it gets none either; the group's common rates use the
// C_est there is.
func TestCalibrationNoResponse(t *testing.T) {
	for _, inProcess := range []bool{false, true} {
		f := newFake(t) // perResponse 0: no CPU time counted
		d := newDriver(f)
		o := &Outcome{Name: "Z", CInProc: 8000, InProcess: inProcess}
		dir := t.TempDir()
		if err := d.Calibrated(o, dir, 8); err != nil || o.CEst != 0 || o.Calibration.Meets {
			t.Fatalf("calibration %+v, C_est %v (%v)", *o.Calibration, o.CEst, err)
		}
		if err := d.Search(o, dir); err != nil || o.Reason != CalibrationNoCEst || f.runs != 1 {
			t.Fatalf("in process above the SLO %v: %q after %d runs (%v)", inProcess, o.Reason, f.runs, err)
		}
		q := &Outcome{Name: "Q", CEstFrom: "Z", CEst: o.CEst}
		if err := d.Search(q, t.TempDir()); err != nil || q.Reason != NoCEstFrom || f.runs != 1 {
			t.Fatalf("comparator: %q after %d runs (%v)", q.Reason, f.runs, err)
		}
	}
	if r, err := CommonRates([]float64{0, 0}, []float64{0, 100}); err != nil || r != [2]float64{50, 80} {
		t.Errorf("common rates with one C_est: %v %v", r, err)
	}
	if _, err := CommonRates([]float64{0}, []float64{0}); err == nil {
		t.Error("common rates without a C_est")
	}
}

// TestCalibrationCountedAttempt: the first attempt is valid and flagged,
// the next two invalid, so the first counts, flagged, and C_est comes
// from it: 5 ms per response gives 1,600; the others' 10 ms would give
// 800.
func TestCalibrationCountedAttempt(t *testing.T) {
	f := newFake(t)
	f.stealAt = func(float64) bool { return true }
	f.invalid = func(run int) []string {
		if run > 1 {
			return []string{"lag"}
		}
		return nil
	}
	f.cpuAt = func(run int) float64 {
		if run == 1 {
			return 0.005
		}
		return 0.010
	}
	d := newDriver(f)
	o := &Outcome{Name: "A", CInProc: 8000}
	if err := d.Calibrated(o, t.TempDir(), 8); err != nil {
		t.Fatal(err)
	}
	if f.runs != 3 || !o.Calibration.Flagged || math.Abs(o.CEst-1600) > 1e-9 {
		t.Fatalf("%d runs, calibration %+v, C_est %v; want 3, flagged, 1600", f.runs, *o.Calibration, o.CEst)
	}
}

// TestTries: a void try runs again, at most twice; an error that is not a
// void ends the block at once.
func TestTries(t *testing.T) {
	var ran []int
	held, n, voids, err := Tries(4, func(try int) error {
		ran = append(ran, try)
		if try < 3 {
			return fmt.Errorf("cfg A run-003: %w", ErrFlagged)
		}
		return nil
	})
	if !held || n != 3 || err != nil || len(voids) != 2 || !slices.Equal(ran, []int{1, 2, 3}) || !strings.Contains(voids[0], "cfg A") {
		t.Fatalf("held %v after %d tries (%v), voids %q", held, n, err, voids)
	}
	held, n, voids, err = Tries(4, func(int) error { return ErrVoid })
	if held || n != 3 || err != nil || len(voids) != 3 {
		t.Fatalf("void three times: held %v, %d tries, %v, %v", held, n, voids, err)
	}
	ran = nil
	held, n, _, err = Tries(4, func(try int) error { ran = append(ran, try); return errors.New("disk full") })
	if held || n != 1 || err == nil || !strings.Contains(err.Error(), "block 4") || len(ran) != 1 {
		t.Fatalf("an error: held %v, %d tries, %v", held, n, err)
	}
}
