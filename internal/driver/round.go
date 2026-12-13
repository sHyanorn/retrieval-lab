package driver

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/probe"
)

// Reference runs the CPU and memory probes three times at the round's
// start and returns their medians, the round's references, with whether
// both are steady as R0 requires: each probe's three runs within half its
// flag threshold of their median.
func Reference(env Env) (ref References, cpu3 []time.Duration, mem3 []float64, steady bool, err error) {
	var c, m []float64
	for range 3 {
		ct, err := env.CPU()
		if err != nil {
			return ref, nil, nil, false, err
		}
		mt, err := env.Memory()
		if err != nil {
			return ref, nil, nil, false, err
		}
		cpu3, mem3 = append(cpu3, ct), append(mem3, mt)
		c, m = append(c, float64(ct)), append(m, mt)
	}
	rc, err := probe.Reference(c)
	if err != nil {
		return ref, nil, nil, false, err
	}
	rm, err := probe.Reference(m)
	if err != nil {
		return ref, nil, nil, false, err
	}
	sc, err := probe.Steady(c, probe.CPUThreshold)
	if err != nil {
		return ref, nil, nil, false, err
	}
	sm, err := probe.Steady(m, probe.MemoryThreshold)
	if err != nil {
		return ref, nil, nil, false, err
	}
	return References{time.Duration(rc), rm}, cpu3, mem3, sc && sm, nil
}

// ServerCPUs is the server's vCPUs, by which C_inproc and C_est divide.
const ServerCPUs = 8

// CInProc is vcpus over the mean time per query in process (D050).
func CInProc(vcpus int, mean time.Duration) float64 { return float64(vcpus) / mean.Seconds() }

// CEst is the estimate the capacity search starts from (D050): vcpus over
// the server's CPU time per response in the calibration run's window.
func CEst(vcpus int, cpuSeconds float64, responses int) float64 {
	return float64(vcpus) / (cpuSeconds / float64(responses))
}

// InProcessRates are the rates, as factors of C_est, at which a
// configuration whose p99 in process exceeds its SLO runs once each,
// instead of a capacity search.
var InProcessRates = []float64{0.4, 0.6, 0.8, 1.0}

// CommonRates are a group's two common rates: 0.5 and 0.8 times the lowest
// capacity among its configurations that have one, or times the lowest
// C_est if none has, among those that have one.
func CommonRates(capacities, cests []float64) ([2]float64, error) {
	if len(capacities) != len(cests) || len(cests) == 0 {
		return [2]float64{}, errors.New("driver: one capacity and one C_est per configuration")
	}
	base := 0.0
	for _, c := range capacities {
		if c > 0 && (base == 0 || c < base) {
			base = c
		}
	}
	if base == 0 {
		// The lowest C_est, of those there are (D050, Limits).
		for _, c := range cests {
			if c > 0 && (base == 0 || c < base) {
				base = c
			}
		}
		if base == 0 {
			return [2]float64{}, errors.New("driver: no configuration of the group has a capacity or a C_est")
		}
	}
	return [2]float64{0.5 * base, 0.8 * base}, nil
}

// Repetitions is the runs of each common rate.
const Repetitions = 3

// Interleaved is the order of a round's repeated runs: the configurations
// in the order given, once each, Repetitions times (A B C A B C A B C).
func Interleaved(cfgs []string) []string {
	out := make([]string, 0, Repetitions*len(cfgs))
	for range Repetitions {
		out = append(out, cfgs...)
	}
	return out
}

// BlockOrder is the order of block b's configurations (D046), drawn from
// seed: cfgs shuffled by a PCG generator seeded with seed and b.
func BlockOrder(cfgs []string, seed uint64, b int) []string {
	out := slices.Clone(cfgs)
	r := rand.New(rand.NewPCG(seed, uint64(b)))
	r.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}

// Block runs fn for each configuration of block b in BlockOrder; a void
// block (ErrVoid) runs again, at most twice. It returns whether the block
// held, and the number of tries.
func Block(cfgs []string, seed uint64, b int, fn func(cfg string, try int) error) (bool, int, error) {
	order := BlockOrder(cfgs, seed, b)
	for try := 1; try <= Attempts; try++ {
		var err error
		for _, c := range order {
			if err = fn(c, try); err != nil {
				break
			}
		}
		switch {
		case err == nil:
			return true, try, nil
		case !errors.Is(err, ErrVoid):
			return false, try, fmt.Errorf("block %d: %w", b, err)
		}
	}
	return false, Attempts, nil
}

// Tries runs block b's try function, try 1 and, while a try returns
// ErrVoid, again, at most Attempts tries in all (D046). It returns whether
// the block held, the tries run and the reason each void try gave.
func Tries(b int, try func(t int) error) (held bool, tries int, voids []string, err error) {
	for t := 1; t <= Attempts; t++ {
		err := try(t)
		switch {
		case err == nil:
			return true, t, voids, nil
		case !errors.Is(err, ErrVoid):
			return false, t, voids, fmt.Errorf("block %d: %w", b, err)
		}
		voids = append(voids, err.Error())
	}
	return false, Attempts, voids, nil
}
