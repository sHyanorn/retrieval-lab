package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/driver"
	"github.com/sHyanorn/retrieval-lab/internal/probe"
)

// Blocks is a plan of D046's blocks on one pod (D052): its served
// configurations, the plan's configs, or its comparisons in process,
// never both.
type Blocks struct {
	Kind    string `json:"kind"` // "served" or "in_process"
	Seed    uint64 `json:"seed"` // of each block's order
	Numbers []int  `json:"numbers"`
	// First: the first of Numbers is the first block of the first pod,
	// whose capacities give the common rates of the groups Common leaves
	// out; if it is void three times, the next block takes its place as
	// the first block.
	First  bool                  `json:"first,omitempty"`
	Common map[string][2]float64 `json:"common,omitempty"`
	// InProcess are the comparisons in process, each run as a timing.
	InProcess []Timing `json:"in_process,omitempty"`
}

// BlockRecord is a block's record in blocks.json.
type BlockRecord struct {
	Number int      `json:"number"`
	Order  []string `json:"order"`
	Held   bool     `json:"held"`
	Tries  int      `json:"tries"`
	Voids  []string `json:"voids"` // the reason each void try gave
	// Outcomes are the served configurations' records in the last try.
	Outcomes []driver.BlockOutcome `json:"outcomes,omitempty"`
	// Common is the groups' common rates of the block.
	Common map[string][2]float64 `json:"common_rates,omitempty"`
	// Dir is the last try's directory.
	Dir string `json:"dir"`
}

const (
	served    = "served"
	inProcess = "in_process"
)

// blocks runs the plan's blocks and writes blocks.json after each.
func (p *pod) blocks(d *driver.Driver) error {
	bl := p.plan.Blocks
	rec := map[string]any{"kind": bl.Kind, "seed": bl.Seed, "numbers": bl.Numbers, "first": bl.First, "plan_common": bl.Common}
	var records []BlockRecord
	common := map[string][2]float64{}
	for g, r := range bl.Common {
		common[g] = r
	}
	first := bl.First
	d.Blocks = true
	var names []string
	var cfgs []driver.BlockConfig
	if bl.Kind == served {
		for i := range p.plan.Configs {
			c := &p.plan.Configs[i]
			names = append(names, c.Name)
			bc := driver.BlockConfig{Name: c.Name, CEstFrom: c.CEstFrom, SLO: time.Duration(c.SLOMS * 1e6), Groups: c.Groups}
			if c.CEstFrom == "" {
				mean, p99, err := c.inProcess()
				if err != nil {
					return err
				}
				bc.CInProc, bc.InProcess = driver.CInProc(len(p.assign.Server), time.Duration(mean*1e6)), p99 > c.SLOMS
			}
			if c.Selection != "" {
				var err error
				if bc.Served, err = c.served(); err != nil {
					return err
				}
			}
			cfgs = append(cfgs, bc)
		}
		for i := range p.plan.Configs {
			if err := p.start(&p.plan.Configs[i]); err != nil {
				return err
			}
		}
	} else {
		for _, t := range bl.InProcess {
			names = append(names, t.Name)
		}
	}
	for _, b := range bl.Numbers {
		r := BlockRecord{Number: b, Order: driver.BlockOrder(names, bl.Seed, b), Voids: []string{}}
		var err error
		r.Held, r.Tries, r.Voids, err = driver.Tries(b, func(t int) error {
			r.Dir = filepath.Join(p.plan.Out, fmt.Sprintf("block-%d", b), fmt.Sprintf("try-%d", t))
			if err := os.MkdirAll(r.Dir, 0o755); err != nil {
				return err
			}
			if bl.Kind == inProcess {
				return p.inProcessBlock(r.Order, r.Dir)
			}
			var err error
			r.Outcomes, r.Common, err = d.Served(driver.ServedBlock{Number: b, Seed: bl.Seed, First: first, Common: common,
				Configs: cfgs, Out: r.Dir, VCPUs: len(p.assign.Server), Use: p.use})
			return err
		})
		if r.Voids == nil {
			r.Voids = []string{}
		}
		records = append(records, r)
		if err == nil && bl.Kind == served && first && r.Held {
			common, first = r.Common, false
		}
		rec["blocks"], rec["common"] = records, common
		if werr := write(filepath.Join(p.plan.Out, "blocks.json"), rec); werr != nil || err != nil {
			return errors.Join(err, werr)
		}
	}
	return nil
}

// use makes the named configuration the current one.
func (p *pod) use(name string) {
	i := slices.IndexFunc(p.plan.Configs, func(c Config) bool { return c.Name == name })
	p.cur = &p.plan.Configs[i]
}

// inProcessBlock runs one try of a block of comparisons in process: each
// entry's timing in the block's order, on one server vCPU; a throttled
// timing voids the try (D046).
func (p *pod) inProcessBlock(order []string, dir string) error {
	for _, name := range order {
		i := slices.IndexFunc(p.plan.Blocks.InProcess, func(t Timing) bool { return t.Name == name })
		c0, err := p.Counters()
		if err != nil {
			return err
		}
		if err := p.timing(p.plan.Blocks.InProcess[i], filepath.Join(dir, name)); err != nil {
			return err
		}
		c1, err := p.Counters()
		if err != nil {
			return err
		}
		if c0.Throttle.Known && c1.Throttle.Known {
			throttled, err := probe.Throttled(c0, c1)
			if err != nil {
				return err
			}
			if throttled {
				return fmt.Errorf("%s: %w", name, driver.ErrVoid)
			}
		}
	}
	return nil
}

// validateBlocks refuses a block plan that mixes kinds or leaves out what
// a block needs.
func validateBlocks(plan Plan) error {
	bl := plan.Blocks
	if bl == nil {
		return nil
	}
	seen := map[int]bool{}
	for _, b := range bl.Numbers {
		if b < 1 || seen[b] {
			return fmt.Errorf("block numbers %v: each positive and once", bl.Numbers)
		}
		seen[b] = true
	}
	switch {
	case len(bl.Numbers) == 0:
		return errors.New("a block plan names its blocks' numbers")
	case plan.R0 != nil:
		return errors.New("a plan runs R0 or blocks, not both")
	case bl.Kind == inProcess:
		if len(plan.Configs) > 0 || len(bl.InProcess) == 0 || bl.First || len(bl.Common) > 0 {
			return errors.New("a block plan in process has in_process entries and no configurations, first or common rates")
		}
		names := map[string]bool{}
		for _, t := range bl.InProcess {
			if t.Name == "" || len(t.Serve) == 0 || names[t.Name] {
				return fmt.Errorf("in-process entry %q needs a name of its own and arguments", t.Name)
			}
			names[t.Name] = true
		}
	case bl.Kind == served:
		if len(plan.Configs) == 0 || len(bl.InProcess) > 0 {
			return errors.New("a served block plan has configurations and no in_process entries")
		}
		if !bl.First {
			for _, c := range plan.Configs {
				for _, g := range c.Groups {
					if _, ok := bl.Common[g]; !ok {
						return fmt.Errorf("a later block plan gives the common rates of every group, and not of %s", g)
					}
				}
			}
		}
	default:
		return fmt.Errorf("block kind %q, want %s or %s", bl.Kind, served, inProcess)
	}
	return nil
}
