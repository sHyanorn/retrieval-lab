package driver

import (
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// BlockConfig is a served configuration of D046's blocks.
type BlockConfig struct {
	Name   string
	Served string // as in Outcome
	// CInProc and InProcess as in Outcome; CEstFrom names the configuration
	// of this system whose C_est a comparator takes.
	CInProc   float64
	InProcess bool
	CEstFrom  string
	SLO       time.Duration
	Groups    []string
}

// CommonRun is one run of a block at a group's common rate.
type CommonRun struct {
	Group   string   `json:"group"`
	Index   int      `json:"index"` // 1, the lower rate, or 2
	Rate    float64  `json:"rate"`
	P50ms   *float64 `json:"p50_ms"`
	P99ms   *float64 `json:"p99_ms"`
	Valid   bool     `json:"valid"`
	Meets   bool     `json:"meets"`
	Flagged bool     `json:"flagged"`
	Dir     string   `json:"dir"`
}

// BlockOutcome is a configuration's record in one try of a block.
type BlockOutcome struct {
	Outcome
	Common []CommonRun `json:"common"`
}

// ServedBlock is one served block (D046, D050, D052).
type ServedBlock struct {
	Number int
	Seed   uint64 // of the block's order, BlockOrder
	// First: the first block of the first pod, whose capacity searches all
	// run before any common run and give the common rates of the groups
	// that Common leaves out.
	First   bool
	Common  map[string][2]float64
	Configs []BlockConfig
	Out     string // the try's directory
	VCPUs   int    // the server's
	// Use tells the pod which configuration's server the next runs go to.
	Use func(name string)
}

// Served runs one try of a served block, in the block's drawn order: the
// calibration runs of its configurations of this system; then, on the
// first block, every capacity step and, from them, the common rates
// Common leaves out, then every configuration's runs at its groups' common
// rates, once each with the block's number as the seed of the arrivals;
// on a later block each configuration's capacity step and then its common
// runs. A run that voids the block (Measure, in blocks) ends the try with
// ErrVoid. It returns the outcomes in the block's order and the groups'
// common rates.
func (d *Driver) Served(b ServedBlock) ([]BlockOutcome, map[string][2]float64, error) {
	if !d.Blocks {
		return nil, nil, fmt.Errorf("driver: block %d run outside block mode", b.Number)
	}
	byName := map[string]*BlockConfig{}
	var names []string
	for i := range b.Configs {
		byName[b.Configs[i].Name] = &b.Configs[i]
		names = append(names, b.Configs[i].Name)
	}
	order := BlockOrder(names, b.Seed, b.Number)
	outs := make([]BlockOutcome, len(order))
	at := map[string]*BlockOutcome{}
	for i, n := range order {
		c := byName[n]
		outs[i].Outcome = Outcome{Name: n, Served: c.Served, CommonGroup: c.Groups[0], CInProc: c.CInProc, InProcess: c.InProcess, CEstFrom: c.CEstFrom}
		at[n] = &outs[i]
	}
	use := func(n string) {
		b.Use(n)
		d.SLO = byName[n].SLO
	}
	dir := func(n, step string) (string, error) {
		p := filepath.Join(b.Out, n, step)
		return p, os.MkdirAll(p, 0o755)
	}
	// The calibration runs of this system's configurations, first.
	for _, n := range order {
		if byName[n].CEstFrom != "" {
			continue
		}
		use(n)
		p, err := dir(n, "capacity")
		if err != nil {
			return outs, nil, err
		}
		if err := d.Calibrated(&at[n].Outcome, p, b.VCPUs); err != nil {
			return outs, nil, fmt.Errorf("%s calibration: %w", n, err)
		}
	}
	search := func(n string) error {
		o := &at[n].Outcome
		if o.CEstFrom != "" {
			from, ok := at[o.CEstFrom]
			if !ok || from.CEstFrom != "" {
				return fmt.Errorf("driver: %s takes its C_est from %q, not a configuration of this system in the block", n, o.CEstFrom)
			}
			o.CEst = from.CEst
		}
		use(n)
		p, err := dir(n, "capacity")
		if err != nil {
			return err
		}
		if err := d.Search(o, p); err != nil {
			return fmt.Errorf("%s capacity: %w", n, err)
		}
		return nil
	}
	// The groups' common rates, held to the ceiling as they are run and
	// recorded.
	rates := map[string][2]float64{}
	for g, r := range b.Common {
		rates[g] = [2]float64{d.Clamp(r[0]), d.Clamp(r[1])}
	}
	common := func(n string) error {
		use(n)
		for _, g := range byName[n].Groups {
			r, ok := rates[g]
			if !ok {
				return fmt.Errorf("driver: block %d has no common rates for group %s", b.Number, g)
			}
			for i, rate := range r {
				p, err := dir(n, fmt.Sprintf("common-%s-%d", g, i+1))
				if err != nil {
					return err
				}
				run, err := d.Measure(n, p, "run", rate, uint64(b.Number))
				at[n].Common = append(at[n].Common, CommonRun{Group: g, Index: i + 1, Rate: rate, P50ms: run.P50ms,
					P99ms: run.P99ms, Valid: run.Valid(), Meets: run.Meets, Flagged: run.Flagged(), Dir: run.Dir})
				if err != nil {
					return fmt.Errorf("%s common rate %d of %s: %w", n, i+1, g, err)
				}
			}
		}
		return nil
	}
	if !b.First {
		for _, n := range order {
			if err := search(n); err != nil {
				return outs, rates, err
			}
			if err := common(n); err != nil {
				return outs, rates, err
			}
		}
		return outs, rates, nil
	}
	for _, n := range order {
		if err := search(n); err != nil {
			return outs, rates, err
		}
	}
	// The common rates the plan leaves out, from this block's capacities,
	// over each group's configurations in the plan's order.
	groups := map[string][]string{}
	var gorder []string
	for _, c := range b.Configs {
		for _, g := range c.Groups {
			if _, ok := groups[g]; !ok {
				gorder = append(gorder, g)
			}
			groups[g] = append(groups[g], c.Name)
		}
	}
	for _, g := range gorder {
		if _, ok := rates[g]; ok {
			continue
		}
		var caps, cests []float64
		for _, n := range groups[g] {
			caps, cests = append(caps, at[n].Capacity), append(cests, at[n].CEst)
		}
		r, err := CommonRates(caps, cests)
		if err != nil {
			return outs, rates, err
		}
		rates[g] = [2]float64{d.Clamp(r[0]), d.Clamp(r[1])}
	}
	for _, n := range order {
		if err := common(n); err != nil {
			return outs, rates, err
		}
	}
	return outs, rates, nil
}
