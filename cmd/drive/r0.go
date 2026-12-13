package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"syscall"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/driver"
	"github.com/sHyanorn/retrieval-lab/internal/probe"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
	"github.com/sHyanorn/retrieval-lab/internal/serve"
)

// Headroom is the plan's headroom measurement (D048, D051): cmd/stub on
// the server's vCPUs and cmd/load once at each rate on the first n of the
// load generator's vCPUs, for each n of LoadCPUs, which holds load_cpus.
type Headroom struct {
	StubBin string `json:"stub_bin"`
	Addr    string `json:"addr"` // host:port the stub listens on
	// Load is cmd/load's arguments other than -url, -rate, -seed and -out:
	// the dense mode and cmd/stub -write's queries and vectors.
	Load     []string  `json:"load"`
	LoadCPUs []int     `json:"load_cpus"` // [8] on a pod, [8, 4] in R0
	Rates    []float64 `json:"rates"`     // driver.HeadroomRates when empty
}

// R0 names R0's FiQA BM25 configuration among the plan's configurations
// (D051): its calibration run, then three runs at each of R0Rates times
// its C_est, in place of the round's capacity searches and common rates.
type R0 struct {
	Config string `json:"config"`
}

// errR0 is run's error when R0 fails; main exits with status 3.
var errR0 = errors.New("R0 fails: see r0.json")

// headroom runs the plan's headroom measurement into <out>/headroom and
// writes headroom.json; it returns the ceiling.
func (p *pod) headroom(h *Headroom) (float64, error) {
	dir := filepath.Join(p.plan.Out, "headroom")
	if err := os.Mkdir(dir, 0o755); err != nil {
		return 0, err
	}
	stub := exec.Command(p.plan.Probe, "exec", "-cpus", probe.FormatList(p.assign.Server), "--", h.StubBin, "-addr", h.Addr)
	stub.Env = append(os.Environ(), "GOMAXPROCS="+strconv.Itoa(len(p.assign.Server)))
	stub.Stderr = os.Stderr
	if err := stub.Start(); err != nil {
		return 0, err
	}
	defer func() {
		stub.Process.Signal(syscall.SIGTERM) //nolint:errcheck // at the end
		stub.Wait()                          //nolint:errcheck // a signalled stub exits with an error
	}()
	if err := waitHealthy(h.Addr, time.Minute); err != nil {
		return 0, fmt.Errorf("stub: %w", err)
	}
	rates := h.Rates
	if len(rates) == 0 {
		rates = driver.HeadroomRates
	}
	var runs []driver.HeadroomRun
	for _, n := range h.LoadCPUs {
		for _, rate := range rates {
			out := filepath.Join(dir, fmt.Sprintf("cpus-%d-rate-%g", n, rate))
			args := append([]string{"exec", "-cpus", probe.FormatList(p.assign.Load[:n]), "--", p.plan.LoadBin}, h.Load...)
			args = append(args, "-url", "http://"+h.Addr, "-rate", strconv.FormatFloat(rate, 'g', -1, 64), "-seed", "1", "-out", out)
			c := exec.Command(p.plan.Probe, args...)
			c.Env = append(os.Environ(), "GOMAXPROCS="+strconv.Itoa(n))
			c.Stderr = os.Stderr
			if err := c.Run(); err != nil {
				return 0, fmt.Errorf("headroom at %v on %d vCPUs: %w", rate, n, err)
			}
			b, err := os.ReadFile(filepath.Join(out, "summary.json"))
			if err != nil {
				return 0, err
			}
			var s struct {
				LagP99ms float64 `json:"lag_p99_ms"`
				Requests int     `json:"requests"`
				Sent     int     `json:"sent_in_window"`
			}
			if err := json.Unmarshal(b, &s); err != nil {
				return 0, err
			}
			runs = append(runs, driver.HeadroomRun{CPUs: n, Rate: rate, LagP99ms: s.LagP99ms, Requests: s.Requests, Sent: s.Sent, Dir: out})
		}
	}
	ceiling := driver.Ceiling(runs, p.plan.LoadN)
	if err := write(filepath.Join(p.plan.Out, "headroom.json"), map[string]any{"runs": runs, "ceiling": ceiling,
		"ceiling_cpus": p.plan.LoadN}); err != nil {
		return 0, err
	}
	if ceiling == 0 {
		err := fmt.Errorf("headroom: no rate held on %d vCPUs, so the round has no rate to run", p.plan.LoadN)
		if p.plan.R0 != nil {
			return 0, p.r0Fails(map[string]any{"ceiling": 0, "ceiling_cpus": p.plan.LoadN}, err.Error())
		}
		return 0, err
	}
	return ceiling, nil
}

// waitHealthy waits until addr answers GET /healthz with 200.
func waitHealthy(addr string, limit time.Duration) error {
	for deadline := time.Now().Add(limit); time.Now().Before(deadline); time.Sleep(time.Second) {
		resp, err := http.Get("http://" + addr + "/healthz")
		if err == nil {
			resp.Body.Close() //nolint:errcheck // empty
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
	}
	return fmt.Errorf("no answer on %s within %v", addr, limit)
}

// r0 runs R0's FiQA runs on c, whose server runs, and writes r0.json with
// the verdict (D051); it returns errR0 when R0 fails.
func (p *pod) r0(d *driver.Driver, c *Config, steady bool, ceiling float64) error {
	p.cur, d.SLO = c, time.Duration(c.SLOMS*1e6)
	o := driver.Outcome{Name: c.Name}
	mean, _, err := c.inProcess()
	if err != nil {
		return err
	}
	o.CInProc = driver.CInProc(len(p.assign.Server), time.Duration(mean*1e6))
	dir := filepath.Join(p.plan.Out, c.Name, "r0")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if err := d.Calibrated(&o, dir, len(p.assign.Server)); err != nil {
		return err
	}
	if o.CEst <= 0 {
		// No 200 or no CPU time in the calibration window: no rate to run.
		return p.r0Fails(map[string]any{"outcome": o, "ceiling": ceiling, "ceiling_cpus": p.plan.LoadN}, "the calibration run gave no C_est: no response with status 200 or no CPU time in its window")
	}
	rates := make([]float64, len(driver.R0Rates))
	for i, f := range driver.R0Rates {
		rates[i] = d.Clamp(f * o.CEst)
	}
	// Three runs at each rate, interleaved across the rates.
	p99s := make([][]*float64, len(rates))
	counted, flagged := 1, 0
	if o.Calibration.Flagged {
		flagged++
	}
	for rep := 1; rep <= driver.Repetitions; rep++ {
		for i, rate := range rates {
			r, err := d.Measure(c.Name, dir, fmt.Sprintf("rate-%d-rep-%d", i+1, rep), rate, uint64(rep))
			if err != nil {
				return err
			}
			var p99 *float64
			if r.Valid() {
				p99 = r.P99ms
			}
			p99s[i] = append(p99s[i], p99)
			counted++
			if r.Flagged() {
				flagged++
			}
		}
	}
	pass, failed := driver.R0Verdict(steady, p99s)
	attempts := len(d.Runs)
	attemptsFlagged := 0
	for _, r := range d.Runs {
		if r.Flagged() {
			attemptsFlagged++
		}
	}
	if err := write(filepath.Join(p.plan.Out, "r0.json"), map[string]any{
		"pass": pass, "failed": failed, "outcome": o, "rates": rates, "p99_ms": p99s,
		"references_steady": steady, "ceiling": ceiling, "ceiling_cpus": p.plan.LoadN,
		"runs_counted": counted, "runs_counted_flagged": flagged,
		"attempts": attempts, "attempts_flagged": attemptsFlagged,
		"flag_rate": float64(attemptsFlagged) / float64(attempts),
	}); err != nil {
		return err
	}
	if !pass {
		return errR0
	}
	return nil
}

// r0Fails writes r0.json for an R0 that cannot run its FiQA runs and
// returns errR0.
func (p *pod) r0Fails(rec map[string]any, why string) error {
	rec["pass"], rec["failed"] = false, []string{why}
	if err := write(filepath.Join(p.plan.Out, "r0.json"), rec); err != nil {
		return err
	}
	return errR0
}

// validateR0 refuses an R0 plan that would run anything other than R0.
func validateR0(plan Plan) error {
	if plan.R0 == nil {
		return nil
	}
	i := slices.IndexFunc(plan.Configs, func(c Config) bool { return c.Name == plan.R0.Config })
	switch {
	case len(plan.Configs) != 1 || i != 0:
		return fmt.Errorf("an R0 plan has its FiQA configuration %q alone", plan.R0.Config)
	case plan.Headroom == nil || !slices.ContainsFunc(plan.Headroom.LoadCPUs, func(n int) bool { return n < plan.LoadN }):
		return errors.New("an R0 plan measures the headroom on a second, smaller number of vCPUs too (4 on a pod)")
	case plan.Configs[0].CEstFrom != "":
		return errors.New("R0's configuration calibrates its own C_est")
	}
	return nil
}

// timesOf returns the mean and p99 in process, in ms, of a cmd/serve
// -times file over all the queries it times: the medians of the four kept
// passes' means and p99s of the whole time, as D045 takes them.
func timesOf(path string) (mean, p99 float64, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close() //nolint:errcheck // read-only
	recs, err := serve.ReadTimes(f)
	if err != nil {
		return 0, 0, fmt.Errorf("%s: %w", path, err)
	}
	var ids []string
	for _, r := range recs {
		if r.Pass == 0 {
			ids = append(ids, r.Query)
		}
	}
	m, err := selection.Median(recs, ids, selection.Total)
	if err != nil {
		return 0, 0, fmt.Errorf("%s: %w", path, err)
	}
	q, err := selection.MedianP99(recs, ids, selection.Total)
	if err != nil {
		return 0, 0, fmt.Errorf("%s: %w", path, err)
	}
	return float64(m) / 1e6, float64(q) / 1e6, nil
}
