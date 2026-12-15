//go:build linux

package probe

import (
	"fmt"
	"math/rand/v2"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"
)

// cpuSet is the kernel's cpu_set_t of 1,024 CPUs.
type cpuSet [16]uint64

// SetAffinity pins the calling OS thread to cpus. Call runtime.LockOSThread
// first so that the goroutine stays on that thread.
func SetAffinity(cpus []int) error {
	var set cpuSet
	for _, c := range cpus {
		if c < 0 || c >= 64*len(set) {
			return fmt.Errorf("probe: CPU %d out of range", c)
		}
		set[c/64] |= 1 << (c % 64)
	}
	_, _, e := syscall.RawSyscall(syscall.SYS_SCHED_SETAFFINITY, 0, unsafe.Sizeof(set), uintptr(unsafe.Pointer(&set)))
	if e != 0 {
		return fmt.Errorf("probe: sched_setaffinity %v: %w", cpus, e)
	}
	return nil
}

// Affinity returns the CPUs that the thread tid may run on, 0 for the
// calling thread.
func Affinity(tid int) ([]int, error) {
	var set cpuSet
	_, _, e := syscall.RawSyscall(syscall.SYS_SCHED_GETAFFINITY, uintptr(tid), unsafe.Sizeof(set), uintptr(unsafe.Pointer(&set)))
	if e != 0 {
		return nil, fmt.Errorf("probe: sched_getaffinity: %w", e)
	}
	var out []int
	for i, w := range set {
		for b := range 64 {
			if w&(1<<b) != 0 {
				out = append(out, 64*i+b)
			}
		}
	}
	return out, nil
}

// Exec replaces the process with argv run on cpus: the calling thread is
// pinned first, and the new program's threads inherit its affinity.
func Exec(cpus []int, argv []string, env []string) error {
	runtime.LockOSThread()
	if err := SetAffinity(cpus); err != nil {
		return err
	}
	return syscall.Exec(argv[0], argv, env)
}

// Work is the noise probes' single-thread workload: n rounds of a chain of
// multiplications and shifts, each round depending on the one before, so
// that it measures one core's integer pipeline and nothing of memory.
func Work(n int) uint64 {
	x := uint64(0x9e3779b97f4a7c15)
	for range n {
		x ^= x >> 31
		x *= 0xbf58476d1ce4e5b9
		x ^= x >> 27
		x *= 0x94d049bb133111eb
	}
	return x
}

// WorkRounds is the rounds of one run of Work: about 0.2 s on a 2 GHz core.
const WorkRounds = 1 << 26

// CPUProbe runs Work(rounds) twice in a row on each of cpus at once, each
// on a thread pinned to its vCPU, and returns the time each vCPU took on
// the first pass and on the second. The first takes the vCPUs from idle to
// work; the second is the probe's figure (D062). When after is set, each
// thread calls after(i, pass) for cpus[i] right after each pass, pass 0 or
// 1, outside the pass's time.
func CPUProbe(cpus []int, rounds int, after func(i, pass int)) (first, second []time.Duration, err error) {
	// A process started under a narrower affinity has a smaller GOMAXPROCS,
	// and its pinned goroutines would take turns.
	if n := len(cpus) + 1; runtime.GOMAXPROCS(0) < n {
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(n))
	}
	first, second = make([]time.Duration, len(cpus)), make([]time.Duration, len(cpus))
	errs := make([]error, len(cpus))
	var ready, done sync.WaitGroup
	start := make(chan struct{})
	for i, c := range cpus {
		ready.Add(1)
		done.Add(1)
		go func() {
			defer done.Done()
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			errs[i] = SetAffinity([]int{c})
			ready.Done()
			<-start
			if errs[i] != nil {
				return
			}
			for pass, out := range [][]time.Duration{first, second} {
				t := time.Now()
				sink(Work(rounds))
				out[i] = time.Since(t)
				if after != nil {
					after(i, pass)
				}
			}
		}()
	}
	ready.Wait()
	close(start)
	done.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, nil, err
		}
	}
	return first, second, nil
}

// sunk keeps the workloads' results, so that the compiler keeps their work.
var sunk atomic.Uint64

func sink(x uint64) { sunk.Add(x) }

// ChaseBytes is the memory the pointer chase walks, larger than the last
// level cache of the CPUs a pod may have.
const ChaseBytes = 512 << 20

// Chase walks a random cycle through bytes of memory, one 64-byte line per
// step, on a thread pinned to cpu, for d, and returns the mean time of one
// step in nanoseconds. The cycle is drawn from a fixed seed, so every run
// walks the same one.
func Chase(cpu int, bytes int, d time.Duration) (float64, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := SetAffinity([]int{cpu}); err != nil {
		return 0, err
	}
	const line = 8 // uint64s per 64-byte line
	n := bytes / 64
	if n < 2 {
		return 0, fmt.Errorf("probe: %d bytes is too little to chase", bytes)
	}
	mem := make([]uint64, n*line)
	// Sattolo's algorithm: a random permutation of one cycle.
	perm := make([]uint32, n)
	for i := range perm {
		perm[i] = uint32(i)
	}
	r := rand.New(rand.NewPCG(1, 2))
	for i := n - 1; i > 0; i-- {
		j := r.IntN(i)
		perm[i], perm[j] = perm[j], perm[i]
	}
	for i := range n {
		mem[i*line] = uint64(perm[i]) * line
	}
	perm = nil //nolint:ineffassign // lets the collector free it before the timed loop
	var steps int64
	p := uint64(0)
	t := time.Now()
	for time.Since(t) < d {
		for range 4096 {
			p = mem[p]
		}
		steps += 4096
	}
	el := time.Since(t)
	sink(p)
	return float64(el.Nanoseconds()) / float64(steps), nil
}

// Stalls is what the stall probe records over a run.
type Stalls struct {
	Sleeps  int64         `json:"sleeps"`
	Longest time.Duration `json:"longest_ns"` // the longest overrun of a 1 ms sleep
	Over5ms int64         `json:"over_5ms"`   // overruns longer than 5 ms
}

// Stall sleeps 1 ms at a time on a thread pinned to cpu until stop is
// closed, recording each sleep's overrun.
func Stall(cpu int, stop <-chan struct{}) (Stalls, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var s Stalls
	if err := SetAffinity([]int{cpu}); err != nil {
		return s, err
	}
	for {
		select {
		case <-stop:
			return s, nil
		default:
		}
		t := time.Now()
		time.Sleep(time.Millisecond)
		over := time.Since(t) - time.Millisecond
		s.Sleeps++
		s.Longest = max(s.Longest, over)
		if over > 5*time.Millisecond {
			s.Over5ms++
		}
	}
}

// Self is this process's PID.
func Self() int { return os.Getpid() }
