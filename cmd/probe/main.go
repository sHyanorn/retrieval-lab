// Command probe is the serving protocol's probe binary (docs/BENCHMARKS.md,
// Serving protocol, Machine and Noise), one binary for every run of a round:
//
//	probe machine                       the machine record and the vCPUs' assignment (-server, -load)
//	probe cpu -cpus 0-7                 the single-thread workload twice on each vCPU at once
//	probe mem -cpu 16                   2 s of random pointer chasing
//	probe stall -cpu 16                 1 ms sleeps until SIGINT or SIGTERM, then their overruns
//	probe exec -cpus 0-7 -- prog args   prog run pinned to the vCPUs
//
// Each but exec prints one line of JSON; exec becomes the program.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"syscall"
	"time"

	"github.com/sHyanorn/retrieval-lab/internal/probe"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "probe:", err)
		os.Exit(1)
	}
}

func emit(v any) error { return json.NewEncoder(os.Stdout).Encode(v) }

func run(args []string) error {
	if len(args) == 0 {
		return errors.New("want a subcommand: machine, cpu, mem, stall or exec")
	}
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	cpuList := fs.String("cpus", "", "vCPUs, as a kernel CPU list")
	cpu := fs.Int("cpu", -1, "the vCPU")
	rounds := fs.Int("rounds", probe.WorkRounds, "rounds of the workload (cpu)")
	mib := fs.Int("mib", probe.ChaseBytes>>20, "MiB chased (mem)")
	dur := fs.Duration("for", 2*time.Second, "time chased (mem)")
	root := fs.String("root", "/", "root of /proc and /sys")
	server := fs.Int("server", probe.ServerCPUs, "vCPUs of the server (machine)")
	load := fs.Int("load", probe.LoadCPUs, "vCPUs of the load generator (machine)")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	cpus, err := probe.ParseList(*cpuList)
	if err != nil {
		return err
	}
	switch args[0] {
	case "machine":
		aff, err := probe.Affinity(0)
		if err != nil {
			return err
		}
		m, err := probe.ReadMachine(probe.Root(*root), aff)
		if err != nil {
			return err
		}
		a, err := probe.AssignSizes(m, *server, *load)
		out := map[string]any{"machine": m, "assignment": a}
		if err != nil {
			out["assignment_error"] = err.Error()
		}
		return emit(out)
	case "cpu":
		if len(cpus) == 0 {
			return errors.New("cpu: -cpus")
		}
		r := probe.Root(*root)
		state := probe.ReadCPUState(r, cpus)
		// Each thread reads its own vCPU's files right after each pass.
		after := [2][]probe.CPUState{make([]probe.CPUState, len(cpus)), make([]probe.CPUState, len(cpus))}
		first, second, err := probe.CPUProbe(cpus, *rounds, func(i, pass int) { after[pass][i] = probe.ReadCPUState(r, cpus[i:i+1])[0] })
		if err != nil {
			return err
		}
		return emit(probe.CPUReading{CPUs: cpus, Rounds: *rounds, First: first, Second: second, Slowest: probe.Slowest(second),
			State: state, StateAfterFirst: after[0], StateAfterSecond: after[1]})
	case "mem":
		if *cpu < 0 {
			return errors.New("mem: -cpu")
		}
		ns, err := probe.Chase(*cpu, *mib<<20, *dur)
		if err != nil {
			return err
		}
		return emit(map[string]any{"cpu": *cpu, "mib": *mib, "ns_per_step": ns})
	case "stall":
		if *cpu < 0 {
			return errors.New("stall: -cpu")
		}
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
		stop := make(chan struct{})
		go func() { <-sig; close(stop) }()
		s, err := probe.Stall(*cpu, stop)
		if err != nil {
			return err
		}
		return emit(s)
	case "exec":
		rest := fs.Args()
		if len(cpus) == 0 || len(rest) == 0 {
			return errors.New("exec: -cpus and a program")
		}
		path, err := exec.LookPath(rest[0])
		if err != nil {
			return err
		}
		return probe.Exec(cpus, append([]string{path}, rest[1:]...), os.Environ())
	}
	return fmt.Errorf("unknown subcommand %q", args[0])
}
