// Command drive runs one round of the serving protocol on a pod from a plan
// (docs/BENCHMARKS.md, Serving protocol): it records the machine and assigns
// the vCPUs, runs the probes' reference runs, starts each
// configuration's server once on the server's vCPUs, and for each
// configuration runs its calibration run at 0.05 times C_inproc, from its
// mean time in process on half A, which gives C_est (D050), then its
// capacity search from C_est, or, when its p99 in process exceeds its SLO,
// one run at each of 0.4, 0.6, 0.8 and 1.0 times C_est; a calibration
// run that gives no C_est ends the configuration's capacity step, and a
// comparator without a time in process takes the C_est of the
// configuration it is compared with;
// then each group's two common rates, three times each, interleaved across
// the group's configurations; then each configuration's working-set run at
// its group's lower common rate. Every run goes through internal/driver:
// the drain wait, the probes before and after, the stall probe during, and
// the rules of invalid and flagged runs, but for the working-set run, which
// runs once and is exempt from the page-fault and restart rules. No rate
// goes above the plan's ceiling. It records the SHA-256 of its binaries, the
// repository commit they were built from, read from the build information
// Go writes into each, and the container image the plan names, and it
// refuses binaries built from different commits or from a tree with
// uncommitted changes, and to run with GOGC or GOMEMLIMIT set. Before any server starts it runs
// the plan's single-thread timings one at a time, each on one server vCPU
// with GOMAXPROCS=1 set, and records with each the vCPUs its threads were
// allowed, sampled each second. drive itself should run pinned to
// the probes' vCPU (cmd/probe exec).
//
// With a headroom in the plan it first measures the round's ceiling
// against cmd/stub (D051) and writes headroom.json. With r0 in the plan it
// runs, in place of the round, R0's FiQA configuration: its calibration
// run and three runs at each of 0.25, 0.5 and 0.75 times its C_est; it
// writes r0.json with the verdict and exits with status 3 when R0 fails.
//
// With blocks in the plan it runs, in place of the round, D046's blocks
// on this pod (D052): served, the calibration runs of this system's
// configurations and then each configuration's capacity search and its
// runs at the common rates, in each block's drawn order; in process, each
// entry's timing in that order. A void block runs again, at most twice,
// and blocks.json records every block.
//
// It writes into the plan's out directory machine.json, reference.json,
// one directory per configuration and step holding each run's cmd/load
// files and probe.json, and round.json, the outcome; with r0, r0.json in
// place of round.json, and with blocks, blocks.json.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"debug/buildinfo"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/driver"
	"github.com/sHyanorn/retrieval-lab/internal/probe"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

// Config is one configuration of the plan.
type Config struct {
	Name   string   `json:"name"`
	Groups []string `json:"groups"` // its groups; the first gives the working-set rate
	Serve  []string `json:"serve"`  // cmd/serve's arguments, without the program
	Load   []string `json:"load"`   // cmd/load's arguments other than -url, -rate, -seed, -out and -server-pid
	Addr   string   `json:"addr"`   // host:port that Serve listens on
	// Files are the build directory and the encoder's model that the
	// working-set run drops from the page cache and counts.
	Files []string `json:"files"`
	// Bin is the server's binary when it is not serve_bin (Qdrant's); its
	// SHA-256 is recorded.
	Bin string `json:"bin,omitempty"`
	// Each configuration of this system takes its mean time and p99 in
	// process on half A from Selection, cmd/selection's output (D050), or,
	// without one (R0's FiQA BM25), from MeanMS and P99MS; a comparator
	// without a time in process (Qdrant) takes the C_est of the
	// configuration CEstFrom names, which comes before it in the plan. The
	// selection file must select the configuration that Serve and Load
	// serve: its model, tier and settings (served).
	Selection string `json:"selection,omitempty"`
	// Times is a file of cmd/serve -times, which a timing of the plan may
	// write: the mean and p99 in process over all its queries, as D045
	// takes them, for a configuration without a selection (R0's FiQA BM25).
	Times    string  `json:"times,omitempty"`
	MeanMS   float64 `json:"mean_ms,omitempty"`
	P99MS    float64 `json:"p99_ms,omitempty"`
	CEstFrom string  `json:"c_est_from,omitempty"`
	SLOMS    float64 `json:"slo_ms"`
}

// inProcess returns c's mean time and p99 per query in process, in ms,
// from its selection file or the plan.
func (c *Config) inProcess() (mean, p99 float64, err error) {
	if c.Times != "" {
		return timesOf(c.Times)
	}
	if c.Selection == "" {
		return c.MeanMS, c.P99MS, nil
	}
	b, err := os.ReadFile(c.Selection)
	if err != nil {
		return 0, 0, err
	}
	var sel struct {
		Model    string `json:"model"`
		Tier     string `json:"tier"`
		Selected *struct {
			Config string `json:"config"`
		} `json:"selected"`
		MeanNS int64 `json:"mean_ns"`
		P99NS  int64 `json:"p99_ns"`
	}
	if err := json.Unmarshal(b, &sel); err != nil {
		return 0, 0, fmt.Errorf("%s: %w", c.Selection, err)
	}
	if sel.Selected == nil || sel.MeanNS <= 0 || sel.P99NS <= 0 {
		return 0, 0, fmt.Errorf("%s: no selected configuration with its mean_ns and p99_ns", c.Selection)
	}
	if served, err := c.served(); err != nil {
		return 0, 0, fmt.Errorf("%s: %w", c.Selection, err)
	} else if want := sel.Model + " " + sel.Tier + " " + sel.Selected.Config; served != want {
		return 0, 0, fmt.Errorf("%s selects %s, and configuration %s serves %s", c.Selection, want, c.Name, served)
	}
	return float64(sel.MeanNS) / 1e6, float64(sel.P99NS) / 1e6, nil
}

// served names the configuration that c's Serve and Load arguments serve as
// a selection file names its selected one: "<model> <tier> <config>". The tier is end to end when the load sends the query text (no
// -vectors), dense when it sends dense requests with vectors, and hybrid
// when it sends hybrid requests with vectors.
func (c *Config) served() (string, error) {
	model, _ := argValue(c.Serve, "model")
	sc := selection.Config{Encoder: serve.DefaultEncoder, Code: serve.DefaultCode, EF: serve.DefaultEF, DenseDepth: serve.DefaultDenseDepth, BM25Depth: serve.DefaultBM25Depth}
	if v, ok := argValue(c.Serve, "encoder"); ok {
		sc.Encoder = v
	}
	if v, ok := argValue(c.Serve, "code"); ok {
		sc.Code = v
	}
	for name, p := range map[string]*int{"ef": &sc.EF, "dense-depth": &sc.DenseDepth, "bm25-depth": &sc.BM25Depth} {
		if v, ok := argValue(c.Serve, name); ok {
			n, err := strconv.Atoi(v)
			if err != nil {
				return "", fmt.Errorf("configuration %s: -%s %q", c.Name, name, v)
			}
			*p = n
		}
	}
	mode, ok := argValue(c.Load, "mode")
	if !ok {
		mode = "hybrid"
	}
	q, _ := argValue(c.Load, "queries")
	vectors := q != ""
	if seed, ok := argValue(c.Serve, "seed"); ok && seed != "1" {
		return "", fmt.Errorf("configuration %s serves graph %s; a selection is of graph 1", c.Name, seed)
	}
	tier := ""
	switch {
	case !vectors && mode == "hybrid":
		tier = "e2e"
	case vectors && mode == "hybrid":
		tier = "hybrid"
	case vectors && mode == "dense":
		tier = "dense"
		sc.DenseDepth, sc.BM25Depth = 0, 0 // a dense configuration's name has no depths
	default:
		return "", fmt.Errorf("configuration %s serves no tier of a selection (-mode %s, query vectors %t)", c.Name, mode, vectors)
	}
	return model + " " + tier + " " + sc.String(), nil
}

// argValue returns the value of the last flag name in args, written
// -name value or -name=value, with one or two dashes. Unlike Go's flag
// package it does not stop at "--" or at the first argument that is not a
// flag, and it takes the argument after the name as its value.
func argValue(args []string, name string) (string, bool) {
	v, found := "", false
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "-") {
			continue
		}
		a = strings.TrimPrefix(strings.TrimPrefix(a, "-"), "-")
		n, val, hasEq := strings.Cut(a, "=")
		if n != name {
			continue
		}
		switch {
		case hasEq:
			v, found = val, true
		case i+1 < len(args):
			v, found = args[i+1], true
			i++
		default:
			v, found = "", true
		}
	}
	return v, found
}

// Plan is a round's plan.
type Plan struct {
	Round    string  `json:"round"`
	Out      string  `json:"out"`
	Probe    string  `json:"probe"` // the cmd/probe binary
	ServeBin string  `json:"serve_bin"`
	LoadBin  string  `json:"load_bin"`
	Server   int     `json:"server_cpus"` // 8 on a pod
	LoadN    int     `json:"load_cpus"`   // 8 on a pod
	Ceiling  float64 `json:"ceiling"`     // the round's ceiling, 0 for none
	// Image is the container image the pod runs, its name and, where the
	// pod's API shows it, its digest, as the pod script read them.
	Image   string   `json:"image"`
	Configs []Config `json:"configs"`
	// Timings are cmd/serve -times runs on one thread (D045), run one at a
	// time before any server starts.
	Timings []Timing `json:"timings"`
	// Headroom, when set, measures the round's ceiling (D051), which the
	// plan then does not name.
	Headroom *Headroom `json:"headroom,omitempty"`
	// R0, when set, runs R0's FiQA runs and verdict in place of the round.
	R0 *R0 `json:"r0,omitempty"`
	// Blocks, when set, runs D046's blocks in place of the round (D052).
	Blocks *Blocks `json:"blocks,omitempty"`
}

// Timing is one single-thread timing: cmd/serve's arguments, -times among
// them, or, with Bin, another harness's (Lucene's or faiss's), which
// writes cmd/serve -times' records. In a block, "{dir}" in an argument
// stands for the entry's directory of that try.
type Timing struct {
	Name  string   `json:"name"`
	Bin   string   `json:"bin,omitempty"`
	Serve []string `json:"serve"`
}

// TimingRecord is what timing.json records of a timing, so that it shows
// the timing ran on one thread and alone.
type TimingRecord struct {
	Name       string   `json:"name"`
	Args       []string `json:"args"`
	GOMAXPROCS int      `json:"gomaxprocs"`
	CPU        int      `json:"cpu"`
	Affinity   []int    `json:"cpus_allowed"` // the union over the process's threads, read while it ran
	Pinned     bool     `json:"pinned"`       // every read found every thread on CPU alone
	Others     []string `json:"other_measured_processes"`
	Seconds    float64  `json:"seconds"`
}

func main() {
	planPath := flag.String("plan", "", "the round's plan, JSON")
	flag.Parse()
	if err := run(*planPath); err != nil {
		fmt.Fprintln(os.Stderr, "drive:", err)
		if errors.Is(err, errR0) {
			os.Exit(3)
		}
		os.Exit(1)
	}
}

// pod is driver.Env on this machine, for the configuration in cur.
type pod struct {
	plan   Plan
	assign probe.Assignment
	procs  map[string]*exec.Cmd
	cur    *Config
}

func (p *pod) probeJSON(v any, args ...string) error {
	out, err := exec.Command(p.plan.Probe, args...).Output()
	if err != nil {
		return fmt.Errorf("probe %v: %w", args, err)
	}
	return json.Unmarshal(out, v)
}

func (p *pod) CPU() (probe.CPUReading, error) {
	var r probe.CPUReading
	err := p.probeJSON(&r, "cpu", "-cpus", probe.FormatList(p.assign.Server))
	return r, err
}

func (p *pod) Memory() (float64, error) {
	var r struct {
		NS float64 `json:"ns_per_step"`
	}
	err := p.probeJSON(&r, "mem", "-cpu", strconv.Itoa(p.assign.Probe))
	return r.NS, err
}

func (p *pod) Stall() (func() (probe.Stalls, error), error) {
	c := exec.Command(p.plan.Probe, "stall", "-cpu", strconv.Itoa(p.assign.Probe))
	var out bytes.Buffer
	c.Stdout = &out
	if err := c.Start(); err != nil {
		return nil, err
	}
	return func() (probe.Stalls, error) {
		var s probe.Stalls
		if err := c.Process.Signal(syscall.SIGTERM); err != nil {
			return s, err
		}
		if err := c.Wait(); err != nil {
			return s, fmt.Errorf("stall probe: %w", err)
		}
		return s, json.Unmarshal(out.Bytes(), &s)
	}, nil
}

func (p *pod) Counters() (probe.Counters, error) { return probe.ReadCounters("/", p.assign.Server) }

func (p *pod) pid() int { return p.procs[p.cur.Name].Process.Pid }

func (p *pod) Server() (probe.Proc, error) { return probe.ReadProc("/", p.pid()) }

func (p *pod) Machine() (probe.Machine, error) {
	aff, err := probe.Affinity(0)
	if err != nil {
		return probe.Machine{}, err
	}
	// The record is of the pod's vCPUs, whatever this process is pinned
	// to: the cgroup's cpuset.
	m, err := probe.ReadMachine("/", aff)
	if err != nil {
		return m, err
	}
	cpus, err := probe.ParseList(m.Cgroup.Cpuset)
	if err != nil || len(cpus) == 0 {
		return m, err
	}
	return probe.ReadMachine("/", cpus)
}

func (p *pod) Idle() (time.Duration, bool, error) {
	return probe.Idle("/", p.pid(), 0.05, time.Second, 60*time.Second)
}

func (p *pod) Load(dir string, rate float64, seed uint64) (driver.LoadSummary, error) {
	out := filepath.Join(dir, "load")
	args := append([]string{"exec", "-cpus", probe.FormatList(p.assign.Load), "--", p.plan.LoadBin}, p.cur.Load...)
	args = append(args, "-url", "http://"+p.cur.Addr, "-rate", strconv.FormatFloat(rate, 'g', -1, 64),
		"-seed", strconv.FormatUint(seed, 10), "-out", out, "-server-pid", strconv.Itoa(p.pid()),
		"-slo", (time.Duration(p.cur.SLOMS * 1e6)).String())
	c := exec.Command(p.plan.Probe, args...)
	c.Env = append(os.Environ(), "GOMAXPROCS="+strconv.Itoa(len(p.assign.Load)))
	c.Stderr = os.Stderr
	var s driver.LoadSummary
	if err := c.Run(); err != nil {
		return s, fmt.Errorf("load: %w", err)
	}
	b, err := os.ReadFile(filepath.Join(out, "summary.json"))
	if err != nil {
		return s, err
	}
	return s, json.Unmarshal(b, &s)
}

// timing runs t's cmd/serve on the first server vCPU with GOMAXPROCS=1 and
// writes its record to dir/timing.json: <out>/timings/<name> before the
// round, <try>/<name> in a block.
func (p *pod) timing(t Timing, dir string) error {
	r := TimingRecord{Name: t.Name, Args: t.Serve, GOMAXPROCS: 1, CPU: p.assign.Server[0], Others: []string{}}
	for name, c := range p.procs {
		if c.ProcessState == nil {
			r.Others = append(r.Others, name)
		}
	}
	if len(r.Others) > 0 {
		return fmt.Errorf("timing %s: measured processes %v are running", t.Name, r.Others)
	}
	bin := p.plan.ServeBin
	if t.Bin != "" {
		bin = t.Bin
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	args := []string{"exec", "-cpus", strconv.Itoa(r.CPU), "--", bin}
	for _, a := range t.Serve {
		args = append(args, strings.ReplaceAll(a, "{dir}", dir))
	}
	r.Args = args[4:]
	cmd := exec.Command(p.plan.Probe, args...)
	cmd.Env = append(os.Environ(), "GOMAXPROCS=1")
	cmd.Stderr = os.Stderr
	start := time.Now()
	if err := cmd.Start(); err != nil {
		return err
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	r.Pinned = true
	seen := map[int]bool{}
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		select {
		case err := <-done:
			if err != nil {
				return fmt.Errorf("timing %s: %w", t.Name, err)
			}
			r.Seconds = time.Since(start).Seconds()
			for c := range seen {
				r.Affinity = append(r.Affinity, c)
			}
			slices.Sort(r.Affinity)
			if len(r.Affinity) == 0 {
				return fmt.Errorf("timing %s ended before its threads could be read", t.Name)
			}
			return write(filepath.Join(dir, "timing.json"), r)
		case <-tick.C:
			if pr, err := probe.ReadProc("/", cmd.Process.Pid); err == nil {
				r.Pinned = r.Pinned && pr.Pinned && slices.Equal(pr.Affinity, []int{r.CPU})
				for _, c := range pr.Affinity {
					seen[c] = true
				}
			}
		}
	}
}

// start starts c's server on the server's vCPUs and waits until it answers.
func (p *pod) start(c *Config) error {
	bin := p.plan.ServeBin
	if c.Bin != "" {
		bin = c.Bin
	}
	args := append([]string{"exec", "-cpus", probe.FormatList(p.assign.Server), "--", bin}, c.Serve...)
	cmd := exec.Command(p.plan.Probe, args...)
	cmd.Env = append(os.Environ(), "GOMAXPROCS="+strconv.Itoa(len(p.assign.Server)))
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return err
	}
	p.procs[c.Name] = cmd
	for deadline := time.Now().Add(10 * time.Minute); time.Now().Before(deadline); time.Sleep(time.Second) {
		resp, err := http.Get("http://" + c.Addr + "/healthz")
		if err == nil {
			resp.Body.Close() //nolint:errcheck // empty
			if resp.StatusCode == http.StatusOK {
				pr, err := probe.ReadProc("/", cmd.Process.Pid)
				if err == nil && !slices.Equal(pr.Affinity, p.assign.Server) {
					return fmt.Errorf("%s: the server runs on vCPUs %v, not %v", c.Name, pr.Affinity, p.assign.Server)
				}
				return err
			}
		}
	}
	return fmt.Errorf("%s: no answer on %s within 10 minutes", c.Name, c.Addr)
}

func (p *pod) stop(c *Config) error {
	cmd := p.procs[c.Name]
	if cmd == nil || cmd.ProcessState != nil {
		return nil
	}
	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		return err
	}
	_ = cmd.Wait() //nolint:errcheck // a signalled server exits with an error
	return nil
}

// Outcome is a configuration's outcome in round.json: its capacity step
// (D050) and what follows.
type Outcome struct {
	driver.Outcome
	Common [2]float64 `json:"common_rates"`
	// CommonFlagged: a run at that common rate counts flagged.
	CommonFlagged [2]bool `json:"common_flagged"`
	Resident      int64   `json:"working_set_pages"`
	FilePages     int64   `json:"file_pages"`
	PageBytes     int     `json:"page_bytes"`
}

func run(planPath string) error {
	b, err := os.ReadFile(planPath)
	if err != nil {
		return err
	}
	var plan Plan
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&plan); err != nil {
		return fmt.Errorf("%s: %w", planPath, err)
	}
	if err := validate(plan); err != nil {
		return fmt.Errorf("%s: %w", planPath, err)
	}
	if err := os.Mkdir(plan.Out, 0o755); err != nil {
		return err
	}
	p := &pod{plan: plan, procs: map[string]*exec.Cmd{}}
	m, err := p.Machine()
	if err != nil {
		return err
	}
	if p.assign, err = probe.AssignSizes(m, plan.Server, plan.LoadN); err != nil {
		return err
	}
	for _, v := range []string{"GOGC", "GOMEMLIMIT"} {
		if _, set := os.LookupEnv(v); set {
			return fmt.Errorf("%s is set: the protocol runs Go with its default and no limit", v)
		}
	}
	self, err := os.Executable()
	if err != nil {
		return err
	}
	sums := map[string]string{}
	infos := map[string]*debug.BuildInfo{}
	bins := []string{self, plan.Probe, plan.ServeBin, plan.LoadBin}
	if plan.Headroom != nil {
		bins = append(bins, plan.Headroom.StubBin)
	}
	for _, bin := range bins {
		if sums[bin], err = sha256File(bin); err != nil {
			return err
		}
		if infos[bin], err = buildinfo.ReadFile(bin); err != nil {
			return fmt.Errorf("%s: %w", bin, err)
		}
	}
	// Other servers' binaries (Qdrant's) are not built from this
	// repository: their SHA-256 alone is recorded.
	others := []string{}
	for _, c := range plan.Configs {
		others = append(others, c.Bin)
	}
	if plan.Blocks != nil {
		for _, t := range plan.Blocks.InProcess {
			others = append(others, t.Bin)
		}
	}
	for _, bin := range others {
		if bin == "" {
			continue
		}
		path, err := exec.LookPath(bin)
		if err != nil {
			return err
		}
		if sums[bin], err = sha256File(path); err != nil {
			return err
		}
	}
	builds, commit, err := commitOf(infos)
	if err != nil {
		return err
	}
	pod := map[string]string{}
	for _, v := range []string{"RUNPOD_POD_ID", "RUNPOD_DC_ID", "RUNPOD_POD_HOSTNAME"} {
		if s, ok := os.LookupEnv(v); ok {
			pod[v] = s
		}
	}
	if err := write(filepath.Join(plan.Out, "machine.json"), map[string]any{"machine": m, "assignment": p.assign,
		"binaries_sha256": sums, "builds": builds, "commit": commit, "image": plan.Image, "pod": pod}); err != nil {
		return err
	}
	// The server vCPUs' cpufreq driver and governor, once per round, and
	// every set of reference runs; a round whose last set is not steady
	// goes on, marked (D062).
	cpufreq := probe.ReadCPUPolicy("/", p.assign.Server)
	ref, sets, err := driver.Reference(p)
	if err != nil {
		return err
	}
	steady := sets[0].Steady // R0's test (D051)
	if err := write(filepath.Join(plan.Out, "reference.json"), map[string]any{"reference": ref, "sets": sets,
		"reference_unsteady": !sets[len(sets)-1].Steady, "cpufreq": cpufreq}); err != nil {
		return err
	}
	// The ceiling, measured before the timings (D051).
	if plan.Headroom != nil {
		if plan.Ceiling, err = p.headroom(plan.Headroom); err != nil {
			return err
		}
	}
	// Single-thread timings, one at a time, before any server runs.
	for _, t := range plan.Timings {
		if err := p.timing(t, filepath.Join(plan.Out, "timings", t.Name)); err != nil {
			return err
		}
	}
	d := &driver.Driver{Env: p, Ref: ref, Machine: m, Ceiling: plan.Ceiling}
	defer func() {
		for i := range plan.Configs {
			if p.procs[plan.Configs[i].Name] != nil {
				p.stop(&plan.Configs[i]) //nolint:errcheck // at exit
			}
		}
	}()
	// No run of the round goes above its ceiling (D048).
	clamp := func(r float64) float64 {
		if plan.Ceiling > 0 {
			return min(r, plan.Ceiling)
		}
		return r
	}
	if plan.Blocks != nil {
		return p.blocks(d)
	}
	if plan.R0 != nil {
		c := &plan.Configs[0]
		if err := p.start(c); err != nil {
			return err
		}
		return p.r0(d, c, steady, plan.Ceiling)
	}
	outcomes := map[string]*Outcome{}
	groups := map[string][]*Config{}
	var order []string
	for i := range plan.Configs {
		c := &plan.Configs[i]
		if err := p.start(c); err != nil {
			return err
		}
		for _, g := range c.Groups {
			if _, ok := groups[g]; !ok {
				order = append(order, g)
			}
			groups[g] = append(groups[g], c)
		}
	}
	// Capacity steps (D050): the calibration run, then the capacity search,
	// or the four rates of a p99 in process above the SLO; a comparator
	// takes the C_est of the configuration it is compared with.
	for i := range plan.Configs {
		c := &plan.Configs[i]
		p.cur, d.SLO = c, time.Duration(c.SLOMS*1e6)
		o := &Outcome{Outcome: driver.Outcome{Name: c.Name, CommonGroup: c.Groups[0], CEstFrom: c.CEstFrom}}
		if c.Selection != "" {
			if o.Served, err = c.served(); err != nil {
				return err
			}
		}
		outcomes[c.Name] = o
		dir := filepath.Join(plan.Out, c.Name, "capacity")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		if c.CEstFrom != "" {
			o.CEst = outcomes[c.CEstFrom].CEst
		} else {
			mean, p99, err := c.inProcess()
			if err != nil {
				return err
			}
			o.CInProc, o.InProcess = driver.CInProc(len(p.assign.Server), time.Duration(mean*1e6)), p99 > c.SLOMS
			if err := d.Calibrated(&o.Outcome, dir, len(p.assign.Server)); err != nil {
				return err
			}
		}
		if err := d.Search(&o.Outcome, dir); err != nil {
			return err
		}
	}
	// Common rates, interleaved within each group.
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
		for ri, rate := range rates {
			seen := map[string]int{}
			for _, name := range driver.Interleaved(names) {
				c := byName[name]
				p.cur, d.SLO = c, time.Duration(c.SLOMS*1e6)
				first := g == byName[name].Groups[0]
				if first {
					outcomes[name].Common = rates
				}
				seen[name]++
				dir := filepath.Join(plan.Out, name, fmt.Sprintf("common-%s-%d", g, ri+1))
				r, err := d.Measure(name, dir, fmt.Sprintf("rep-%d", seen[name]), rate, uint64(seen[name]))
				if err != nil {
					return err
				}
				if first && r.Flagged() {
					outcomes[name].CommonFlagged[ri] = true
				}
			}
		}
	}
	// Working sets at the lower common rate, after every timed run, each
	// server alone: a page another process maps stays in the page cache.
	for i := range plan.Configs {
		if err := p.stop(&plan.Configs[i]); err != nil {
			return err
		}
	}
	for i := range plan.Configs {
		c := &plan.Configs[i]
		o := outcomes[c.Name]
		files, err := driver.Files(c.Files...)
		if err != nil {
			return err
		}
		if err := driver.DropCache(files); err != nil {
			return err
		}
		if err := p.start(c); err != nil {
			return err
		}
		p.cur, d.SLO = c, time.Duration(c.SLOMS*1e6)
		dir := filepath.Join(plan.Out, c.Name, "working-set")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		// A configuration name of its own: the restart rule does not hold.
		// The pages are counted as soon as the window ends, before the
		// probes after the run.
		d.AfterLoad = func() (err error) {
			o.Resident, o.FilePages, err = driver.Resident(files)
			return err
		}
		_, err = d.Once(c.Name+"#working-set", dir, o.Common[0], 1, 1)
		d.AfterLoad = nil
		if err != nil {
			return err
		}
		if err := p.stop(c); err != nil {
			return err
		}
		o.PageBytes = os.Getpagesize()
	}
	var list []*Outcome
	for _, c := range plan.Configs {
		list = append(list, outcomes[c.Name])
	}
	return write(filepath.Join(plan.Out, "round.json"), map[string]any{"round": plan.Round, "outcomes": list, "runs": len(d.Runs)})
}

// validate refuses a plan with a field left out that would give a silent
// wrong outcome.
func validate(plan Plan) error {
	if plan.Out == "" || plan.Probe == "" || plan.ServeBin == "" || plan.LoadBin == "" || plan.Image == "" || plan.Server < 1 || plan.LoadN < 1 || plan.Ceiling < 0 {
		return errors.New("the plan needs out, probe, serve_bin, load_bin, image, server_cpus and load_cpus, and no negative ceiling")
	}
	if h := plan.Headroom; h != nil {
		switch {
		case plan.Ceiling != 0:
			return errors.New("the plan measures its ceiling and names one too")
		case h.StubBin == "" || h.Addr == "" || len(h.Load) == 0:
			return errors.New("the headroom needs stub_bin, addr and load")
		case !slices.Contains(h.LoadCPUs, plan.LoadN) || slices.ContainsFunc(h.LoadCPUs, func(n int) bool { return n < 1 || n > plan.LoadN }):
			return fmt.Errorf("the headroom's load_cpus %v must hold load_cpus %d and none above it", h.LoadCPUs, plan.LoadN)
		case len(slices.Compact(slices.Sorted(slices.Values(h.LoadCPUs)))) != len(h.LoadCPUs) || len(slices.Compact(slices.Sorted(slices.Values(h.Rates)))) != len(h.Rates):
			return errors.New("the headroom names a number of vCPUs or a rate twice")
		}
	}
	if err := validateR0(plan); err != nil {
		return err
	}
	if err := validateBlocks(plan); err != nil {
		return err
	}
	names := map[string]bool{}
	for _, c := range plan.Configs {
		switch {
		case c.Name == "" || c.Addr == "" || len(c.Groups) == 0 || len(c.Files) == 0:
			return fmt.Errorf("configuration %q needs a name, addr, groups and files", c.Name)
		case !(c.SLOMS > 0):
			return fmt.Errorf("configuration %s needs a positive slo_ms", c.Name)
		case names[c.Name]:
			return fmt.Errorf("configuration %s twice", c.Name)
		}
		// Exactly one source of its C_est (D050).
		switch {
		case c.CEstFrom != "":
			if c.Selection != "" || c.Times != "" || c.MeanMS != 0 || c.P99MS != 0 {
				return fmt.Errorf("configuration %s takes its C_est from %s and has a time in process too", c.Name, c.CEstFrom)
			}
			if !names[c.CEstFrom] || slices.ContainsFunc(plan.Configs, func(o Config) bool { return o.Name == c.CEstFrom && o.CEstFrom != "" }) {
				return fmt.Errorf("configuration %s takes its C_est from %q, which is not a configuration of this system before it", c.Name, c.CEstFrom)
			}
		case c.Selection != "" || c.Times != "":
			if c.MeanMS != 0 || c.P99MS != 0 || (c.Selection != "" && c.Times != "") {
				return fmt.Errorf("configuration %s has more than one of a selection file, a times file and mean_ms or p99_ms", c.Name)
			}
			// Read now, not hours into the round.
			if c.Selection != "" {
				if _, _, err := c.inProcess(); err != nil {
					return fmt.Errorf("configuration %s: %w", c.Name, err)
				}
			}
			if c.Times != "" && !slices.ContainsFunc(plan.Timings, func(t Timing) bool { return slices.Contains(t.Serve, c.Times) }) {
				if _, _, err := c.inProcess(); err != nil {
					return fmt.Errorf("configuration %s: its times file is neither written by a timing of the plan nor readable: %w", c.Name, err)
				}
			}
		case !(c.MeanMS > 0 && c.P99MS > 0):
			return fmt.Errorf("configuration %s needs a selection file, positive mean_ms and p99_ms, or c_est_from", c.Name)
		}
		names[c.Name] = true
	}
	for _, t := range plan.Timings {
		if t.Name == "" || len(t.Serve) == 0 {
			return errors.New("a timing needs a name and serve arguments")
		}
	}
	return nil
}

// Build is what machine.json records of how a binary was built.
type Build struct {
	Go       string `json:"go"`
	Revision string `json:"vcs_revision"`
	Time     string `json:"vcs_time"`
	Modified string `json:"vcs_modified"`
}

// commitOf returns each binary's build and the one commit they were all
// built from. It refuses binaries without a revision (built outside a git
// checkout or with -buildvcs=false), from a tree with uncommitted changes,
// or from different commits: the commit would not describe the code.
func commitOf(infos map[string]*debug.BuildInfo) (map[string]Build, string, error) {
	builds := map[string]Build{}
	commit := ""
	for _, bin := range slices.Sorted(maps.Keys(infos)) {
		b := Build{Go: infos[bin].GoVersion}
		for _, s := range infos[bin].Settings {
			switch s.Key {
			case "vcs.revision":
				b.Revision = s.Value
			case "vcs.time":
				b.Time = s.Value
			case "vcs.modified":
				b.Modified = s.Value
			}
		}
		switch {
		case b.Revision == "":
			return nil, "", fmt.Errorf("%s records no commit: build it with go build in a git checkout", bin)
		case b.Modified != "false":
			return nil, "", fmt.Errorf("%s was built from a tree with uncommitted changes", bin)
		case commit != "" && b.Revision != commit:
			return nil, "", fmt.Errorf("%s was built from %s, another binary from %s", bin, b.Revision, commit)
		}
		commit = b.Revision
		builds[bin] = b
	}
	return builds, commit, nil
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close() //nolint:errcheck // read-only
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func write(path string, v any) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	err = enc.Encode(v)
	return errors.Join(err, w.Flush(), f.Close())
}
