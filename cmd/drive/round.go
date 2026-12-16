package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"sync"
	"syscall"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/driver"
)

// The round's two stop rules (D064). A run with a response whose top 10
// differs from the in-process one stops the round after that run: round
// writes round.json with the reason and returns errMismatch, and main exits
// with status 4. Before each configuration's capacity step, a configuration
// that would not end before the plan's deadline less timeMargin is skipped;
// the configurations measured get their common rates and working sets, and
// round returns errTime, status 5.
var (
	errMismatch = errors.New("a response's top 10 differs from the in-process one: the round stopped (round.json)")
	errTime     = errors.New("configurations skipped, the time before the deadline being too short for them (round.json)")
)

// The time rule's figures (D064).
const (
	// timeMargin is the time kept free before the deadline.
	timeMargin = 10 * time.Minute
	// runOverhead is a run's time beyond its warm-up and window: the drain
	// wait and the probes before and after it. R0's runs took 86.8 s each
	// with a 20 s warm-up and a 60 s window.
	runOverhead = 7 * time.Second
	// attemptsR0 is the attempts per run at R0's flag rate, 1/6: 1 + p + p².
	attemptsR0 = 1.194
	// searchRuns are a capacity step's runs: the calibration run, the 14
	// rates from 0.4 to 3 times C_est, two midpoints and three confirming
	// runs. inProcessRuns are those of a configuration whose p99 in
	// process exceeds its SLO: the calibration run and four rates.
	searchRuns    = 20
	inProcessRuns = 5
	// laterRuns are a configuration's runs after the capacity steps: three
	// at each common rate and the working-set run.
	laterRuns = 2*driver.Repetitions + 1
	// estRateFactor is the rate, as a factor of C_inproc, at which the
	// estimate puts a configuration's runs before its C_est is known: 0.8
	// times a C_est of a third of C_inproc.
	estRateFactor = 0.8 / 3
)

// servers starts and stops the round's servers and chooses the one that
// the runs of the driver's Env go to; *pod on a pod.
type servers interface {
	start(c *Config) error
	stop(c *Config) error
	choose(c *Config)
}

func (p *pod) choose(c *Config) { p.cur = c }

// watch is the round's driver.Env: the pod's, which after a run in which a
// response's top 10 differed from the in-process one, as cmd/load's
// summary.json counts them, starts no other run.
type watch struct {
	driver.Env
	mismatch string // what the first such run counted, and where
}

func (w *watch) Load(dir string, rate float64, seed uint64) (driver.LoadSummary, error) {
	s, err := w.Env.Load(dir, rate, seed)
	if err != nil {
		return s, err
	}
	var m struct {
		Mismatches int `json:"mismatches"`
	}
	if err := readJSON(filepath.Join(dir, "load", "summary.json"), &m); err != nil {
		return s, err
	}
	if m.Mismatches > 0 && w.mismatch == "" {
		w.mismatch = fmt.Sprintf("%d responses whose top 10 differs from the in-process one in %s", m.Mismatches, dir)
	}
	return s, nil
}

// Idle is the first step of every run (driver.Once): after a mismatch it
// refuses the run.
func (w *watch) Idle() (time.Duration, bool, error) {
	if w.mismatch != "" {
		return 0, false, errMismatch
	}
	return w.Env.Idle()
}

// roundFile is round.json.
type roundFile struct {
	Round    string    `json:"round"`
	Deadline string    `json:"deadline,omitempty"`
	Outcomes []Outcome `json:"outcomes"`
	Runs     int       `json:"runs"`
	// Skipped are the configurations the time rule left out, in the
	// plan's order.
	Skipped []string `json:"skipped"`
	// Stopped is why the round stopped before its end: a mismatch or a
	// signal. Absent when it ran to its end.
	Stopped string `json:"stopped,omitempty"`
}

// record holds round.json. The round sets it as each step ends and after
// each run at a common rate; on SIGTERM, SIGINT or SIGHUP drive writes what
// it holds, with the reason, and exits.
type record struct {
	mu   sync.Mutex
	path string
	f    roundFile
	done bool // written for the last time
}

func newRecord(plan Plan) *record {
	r := &record{path: filepath.Join(plan.Out, "round.json"), f: roundFile{Round: plan.Round, Outcomes: []Outcome{}, Skipped: []string{}}}
	if plan.Deadline > 0 {
		r.f.Deadline = time.Unix(plan.Deadline, 0).UTC().Format(time.RFC3339)
	}
	return r
}

// set records the outcomes so far, by value, and the attempts run.
func (r *record) set(outcomes []*Outcome, runs int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.f.Outcomes = r.f.Outcomes[:0]
	for _, o := range outcomes {
		r.f.Outcomes = append(r.f.Outcomes, *o)
	}
	r.f.Runs = runs
}

func (r *record) skip(name string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.f.Skipped = append(r.f.Skipped, name)
}

// finish writes round.json for the last time, with the reason the round
// stopped, "" when it ran to its end.
func (r *record) finish(stopped string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.done {
		return nil
	}
	r.f.Stopped, r.done = stopped, true
	return write(r.path, r.f)
}

// onSignal writes round.json with what the round holds when drive gets
// SIGTERM, SIGINT or SIGHUP, unless the round wrote it for the last time,
// and exits with status 143. The job that runs drive stops the servers.
func (r *record) onSignal() {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
	go func() {
		sig := <-ch
		if err := r.finish(fmt.Sprintf("stopped by signal %v at %s", sig, time.Now().UTC().Format(time.RFC3339))); err != nil {
			fmt.Fprintln(os.Stderr, "drive:", err)
		}
		os.Exit(143)
	}()
}

// loadTimes returns the warm-up and window of a run of c at rate, as
// cmd/load sets them from c's load arguments and its defaults
// (BENCHMARKS.md, Runs): the window is the longer of -min-window and the
// time -min-count requests take, at most -max-window.
func loadTimes(c *Config, rate float64) (time.Duration, error) {
	warm, minW, maxW, count := 20*time.Second, 60*time.Second, 180*time.Second, 10000
	for name, d := range map[string]*time.Duration{"warmup": &warm, "min-window": &minW, "max-window": &maxW} {
		if v, ok := argValue(c.Load, name); ok {
			var err error
			if *d, err = time.ParseDuration(v); err != nil {
				return 0, fmt.Errorf("configuration %s: -%s %q", c.Name, name, v)
			}
		}
	}
	if v, ok := argValue(c.Load, "min-count"); ok {
		if _, err := fmt.Sscan(v, &count); err != nil {
			return 0, fmt.Errorf("configuration %s: -min-count %q", c.Name, v)
		}
	}
	window := maxW
	if rate > 0 {
		window = min(max(minW, time.Duration(float64(count)/rate*float64(time.Second))), maxW)
	}
	return warm + window, nil
}

// attempts is the attempts per run so far in the round, at least R0's.
func attempts(runs []driver.Run) float64 {
	first := 0
	for _, r := range runs {
		if r.Attempt == 1 {
			first++
		}
	}
	if first == 0 {
		return attemptsR0
	}
	return max(attemptsR0, float64(len(runs))/float64(first))
}

// estimate is the time c's capacity step and its later runs take (D064):
// its calibration run at 0.05 times cinproc, then its other runs at
// estRateFactor times cinproc, each with runOverhead, times the attempts
// per run. A configuration whose p99 in process exceeds its SLO runs
// inProcessRuns in its capacity step, any other searchRuns.
func estimate(c *Config, cinproc float64, above bool, perRun float64) (time.Duration, error) {
	cal, err := loadTimes(c, driver.CalibrationFactor*cinproc)
	if err != nil {
		return 0, err
	}
	run, err := loadTimes(c, estRateFactor*cinproc)
	if err != nil {
		return 0, err
	}
	n := searchRuns + laterRuns
	if above {
		n = inProcessRuns + laterRuns
	}
	t := float64(cal+time.Duration(n-1)*run+time.Duration(n)*runOverhead) * perRun
	return time.Duration(t), nil
}

// reserve is the time the later runs of the configurations measured take:
// in each group, three runs at each of the common rates the measured
// configurations give, and each configuration's working-set run at its
// first group's lower one; at the longest window when the group has no
// common rate yet.
func reserve(measured []*Config, outcomes map[string]*Outcome, perRun float64) (time.Duration, error) {
	byGroup := map[string][]*Config{}
	for _, c := range measured {
		for _, g := range c.Groups {
			byGroup[g] = append(byGroup[g], c)
		}
	}
	var t time.Duration
	for _, c := range measured {
		for gi, g := range c.Groups {
			var caps, cests []float64
			for _, o := range byGroup[g] {
				caps, cests = append(caps, outcomes[o.Name].Capacity), append(cests, outcomes[o.Name].CEst)
			}
			rates, err := driver.CommonRates(caps, cests)
			if err != nil {
				rates = [2]float64{0, 0} // the longest window
			}
			lo, err := loadTimes(c, rates[0])
			if err != nil {
				return 0, err
			}
			hi, err := loadTimes(c, rates[1])
			if err != nil {
				return 0, err
			}
			t += driver.Repetitions * (lo + hi + 2*runOverhead)
			if gi == 0 {
				t += lo + runOverhead
			}
		}
	}
	return time.Duration(float64(t) * perRun), nil
}

// round runs the round's capacity steps, common rates and working sets
// (BENCHMARKS.md, Runs and Memory) with the two stop rules of D064, and
// writes round.json through rec. vcpus are the server's vCPUs; now is the
// clock the time rule reads.
func round(plan Plan, d *driver.Driver, s servers, vcpus int, rec *record, now func() time.Time) error {
	w := &watch{Env: d.Env}
	d.Env = w
	// No run of the round goes above its ceiling (D048).
	clamp := func(r float64) float64 {
		if plan.Ceiling > 0 {
			return min(r, plan.Ceiling)
		}
		return r
	}
	var deadline time.Time
	if plan.Deadline > 0 {
		deadline = time.Unix(plan.Deadline, 0).Add(-timeMargin)
	}
	outcomes := map[string]*Outcome{}
	var measured []*Config
	skipped := 0
	list := func() []*Outcome {
		out := make([]*Outcome, 0, len(measured))
		for _, c := range measured {
			out = append(out, outcomes[c.Name])
		}
		return out
	}
	// stop ends the round early: round.json with the configurations whose
	// capacity steps ended and the reason, and err.
	stop := func(err error) error {
		why := err.Error()
		if errors.Is(err, errMismatch) {
			why = w.mismatch
		}
		rec.set(list(), len(d.Runs))
		return errors.Join(err, rec.finish(why))
	}
	for i := range plan.Configs {
		if err := s.start(&plan.Configs[i]); err != nil {
			return err
		}
	}
	// Capacity steps (D050): the calibration run, then the capacity search,
	// or the four rates of a p99 in process above the SLO; a comparator
	// takes the C_est of the configuration it is compared with. Each is
	// first held to the time left (D064).
	for i := range plan.Configs {
		c := &plan.Configs[i]
		s.choose(c)
		d.SLO = time.Duration(c.SLOMS * 1e6)
		o := &Outcome{Outcome: driver.Outcome{Name: c.Name, CommonGroup: c.Groups[0], CEstFrom: c.CEstFrom}}
		if c.Selection != "" {
			var err error
			if o.Served, err = c.served(); err != nil {
				return err
			}
		}
		if c.CEstFrom != "" {
			from := outcomes[c.CEstFrom]
			if from == nil {
				// The configuration it is compared with was skipped.
				rec.skip(c.Name)
				skipped++
				continue
			}
			o.CEst = from.CEst
		} else {
			mean, p99, err := c.inProcess()
			if err != nil {
				return err
			}
			o.CInProc, o.InProcess = driver.CInProc(vcpus, time.Duration(mean*1e6)), p99 > c.SLOMS
		}
		if !deadline.IsZero() {
			per := attempts(d.Runs)
			cin := o.CInProc
			if c.CEstFrom != "" {
				cin = 3 * o.CEst // its rates are factors of the C_est it takes
			}
			est, err := estimate(c, cin, o.InProcess, per)
			if err != nil {
				return err
			}
			res, err := reserve(measured, outcomes, per)
			if err != nil {
				return err
			}
			if now().Add(est + res).After(deadline) {
				fmt.Fprintf(os.Stderr, "drive: %s skipped at %s: %v for it and %v for the later runs of the %d measured, past %s\n",
					c.Name, now().UTC().Format(time.RFC3339), est.Round(time.Second), res.Round(time.Second), len(measured), deadline.UTC().Format(time.RFC3339))
				rec.skip(c.Name)
				skipped++
				continue
			}
		}
		outcomes[c.Name] = o
		dir := filepath.Join(plan.Out, c.Name, "capacity")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		if c.CEstFrom == "" {
			if err := d.Calibrated(&o.Outcome, dir, vcpus); err != nil {
				if errors.Is(err, errMismatch) {
					return stop(err)
				}
				return err
			}
		}
		if err := d.Search(&o.Outcome, dir); err != nil {
			if errors.Is(err, errMismatch) {
				return stop(err)
			}
			return err
		}
		measured = append(measured, c)
		rec.set(list(), len(d.Runs))
	}
	// Common rates, interleaved within each group, over the configurations
	// measured.
	var order []string
	groups := map[string][]*Config{}
	for _, c := range measured {
		for _, g := range c.Groups {
			if _, ok := groups[g]; !ok {
				order = append(order, g)
			}
			groups[g] = append(groups[g], c)
		}
	}
	for _, g := range order {
		var caps, cests []float64
		byName := map[string]*Config{}
		var names []string
		for _, c := range groups[g] {
			caps, cests = append(caps, outcomes[c.Name].Capacity), append(cests, outcomes[c.Name].CEst)
			byName[c.Name] = c
			names = append(names, c.Name)
		}
		rates, err := driver.CommonRates(caps, cests)
		if err != nil {
			return err
		}
		rates = [2]float64{clamp(rates[0]), clamp(rates[1])}
		// The record takes the group's rates before its first run and each
		// run as it ends, so that a signal keeps what the group has run.
		for _, c := range groups[g] {
			if g == c.Groups[0] {
				outcomes[c.Name].Common = rates
			}
		}
		rec.set(list(), len(d.Runs))
		for ri, rate := range rates {
			seen := map[string]int{}
			for _, name := range driver.Interleaved(names) {
				c := byName[name]
				s.choose(c)
				d.SLO = time.Duration(c.SLOMS * 1e6)
				first := g == c.Groups[0]
				seen[name]++
				dir := filepath.Join(plan.Out, name, fmt.Sprintf("common-%s-%d", g, ri+1))
				r, err := d.Measure(name, dir, fmt.Sprintf("rep-%d", seen[name]), rate, uint64(seen[name]))
				if err != nil {
					if errors.Is(err, errMismatch) {
						return stop(err)
					}
					return err
				}
				if first && r.Flagged() {
					outcomes[name].CommonFlagged[ri] = true
				}
				rec.set(list(), len(d.Runs))
			}
		}
	}
	// Working sets at the lower common rate, after every timed run, each
	// server alone: a page another process maps stays in the page cache.
	for i := range plan.Configs {
		if err := s.stop(&plan.Configs[i]); err != nil {
			return err
		}
	}
	for _, c := range measured {
		o := outcomes[c.Name]
		files, err := driver.Files(c.Files...)
		if err != nil {
			return err
		}
		if err := driver.DropCache(files); err != nil {
			return err
		}
		if err := s.start(c); err != nil {
			return err
		}
		s.choose(c)
		d.SLO = time.Duration(c.SLOMS * 1e6)
		dir := filepath.Join(plan.Out, c.Name, "working-set")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		// A configuration name of its own: the restart rule does not hold.
		// The pages are counted as soon as cmd/load returns, after the
		// window's last request is answered, before the probes after the run.
		d.AfterLoad = func() (err error) {
			o.Resident, o.FilePages, err = driver.Resident(files)
			return err
		}
		_, err = d.Once(c.Name+"#working-set", dir, o.Common[0], 1, 1)
		d.AfterLoad = nil
		if err != nil {
			if errors.Is(err, errMismatch) {
				return stop(err)
			}
			return err
		}
		if err := s.stop(c); err != nil {
			return err
		}
		o.PageBytes = os.Getpagesize()
		rec.set(list(), len(d.Runs))
	}
	rec.set(list(), len(d.Runs))
	if w.mismatch != "" {
		// The round's last run: nothing was left to stop.
		return stop(errMismatch)
	}
	if err := rec.finish(""); err != nil {
		return err
	}
	if skipped > 0 {
		return errTime
	}
	return nil
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}
