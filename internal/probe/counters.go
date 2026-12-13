package probe

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Assignment is the vCPUs of the server, the load generator and the probes
// (Machine): with SMT pairs visible, the two threads of 4 whole cores each
// for the server and the load generator; otherwise the vCPUs in ascending
// order, 8, 8 and 1.
type Assignment struct {
	Server []int `json:"server"`
	Load   []int `json:"load"`
	Probe  int   `json:"probe"`
	Pairs  bool  `json:"smt_pairs"` // the assignment is by SMT pairs
}

// ServerCPUs and LoadCPUs are the vCPUs of the server and of the load
// generator.
const (
	ServerCPUs = 8
	LoadCPUs   = 8
)

// Assign assigns m's vCPUs. The SMT pairs are visible when m's vCPUs hold
// both threads of at least 8 cores of two threads; the cores are then
// taken in the order of their lower thread, and the probes get the lowest
// vCPU left.
func Assign(m Machine) (Assignment, error) { return AssignSizes(m, ServerCPUs, LoadCPUs) }

// AssignSizes is Assign with server and load vCPUs in place of 8 and 8, as
// a rehearsal on a smaller machine needs; pairs are used only when both
// counts are even.
func AssignSizes(m Machine, server, load int) (Assignment, error) {
	need := server + load + 1
	if server < 1 || load < 1 {
		return Assignment{}, fmt.Errorf("probe: %d server and %d load vCPUs", server, load)
	}
	if len(m.CPUs) < need {
		return Assignment{}, fmt.Errorf("probe: %d vCPUs, want at least %d", len(m.CPUs), need)
	}
	in := map[int]bool{}
	for _, c := range m.CPUs {
		in[c] = true
	}
	var cores [][]int
	seen := map[string]bool{}
	for _, c := range m.CPUs {
		sib, err := ParseList(m.Siblings[c])
		if err != nil {
			return Assignment{}, err
		}
		if len(sib) != 2 || !in[sib[0]] || !in[sib[1]] || seen[m.Siblings[c]] {
			continue
		}
		seen[m.Siblings[c]] = true
		cores = append(cores, sib)
	}
	var a Assignment
	used := map[int]bool{}
	if server%2 == 0 && load%2 == 0 && len(cores) >= (server+load)/2 {
		slices.SortFunc(cores, func(x, y []int) int { return x[0] - y[0] })
		a.Pairs = true
		for i, core := range cores[:(server+load)/2] {
			if i < server/2 {
				a.Server = append(a.Server, core...)
			} else {
				a.Load = append(a.Load, core...)
			}
			used[core[0]], used[core[1]] = true, true
		}
		slices.Sort(a.Server)
		slices.Sort(a.Load)
	} else {
		a.Server = slices.Clone(m.CPUs[:server])
		a.Load = slices.Clone(m.CPUs[server : server+load])
		for _, c := range m.CPUs[:server+load] {
			used[c] = true
		}
	}
	for _, c := range m.CPUs {
		if !used[c] {
			a.Probe = c
			break
		}
	}
	return a, nil
}

// CPUTime is one vCPU's line of /proc/stat, in clock ticks: its total over
// every state and its steal.
type CPUTime struct {
	Total uint64 `json:"total"`
	Steal uint64 `json:"steal"`
}

// Throttle is the cgroup's throttling from its cpu.stat. Known is false when
// the file has no nr_throttled, as under cgroup v2 without the cpu
// controller.
type Throttle struct {
	Known       bool   `json:"known"`
	Periods     uint64 `json:"nr_periods"`
	Throttled   uint64 `json:"nr_throttled"`
	ThrottledNS uint64 `json:"throttled_ns"`
}

// Counters are what the driver reads before and after each run.
type Counters struct {
	CPU        map[int]CPUTime `json:"cpu"`
	Throttle   Throttle        `json:"throttle"`
	SwapUsedKB int64           `json:"swap_used_kb"`
}

// ReadCounters reads the times of cpus from /proc/stat, the cgroup's
// cpu.stat (cpu.stat at the cgroup root under v2; under v1 the cpu
// controller's, cpu/ or cpu,cpuacct/) and the swap in use.
func ReadCounters(r Root, cpus []int) (Counters, error) {
	c := Counters{CPU: map[int]CPUTime{}}
	stat, err := r.read("proc/stat")
	if err != nil {
		return c, err
	}
	for _, line := range strings.Split(stat, "\n") {
		f := strings.Fields(line)
		if len(f) < 9 || !strings.HasPrefix(f[0], "cpu") || f[0] == "cpu" {
			continue
		}
		n, err := strconv.Atoi(f[0][3:])
		if err != nil || !slices.Contains(cpus, n) {
			continue
		}
		var t CPUTime
		// user nice system idle iowait irq softirq steal [guest guest_nice]:
		// guest time is counted in user time already, so it is left out.
		for i := 1; i <= 8; i++ {
			v, err := strconv.ParseUint(f[i], 10, 64)
			if err != nil {
				return c, fmt.Errorf("probe: /proc/stat %s: %w", f[0], err)
			}
			t.Total += v
			if i == 8 {
				t.Steal = v
			}
		}
		c.CPU[n] = t
	}
	for _, cpu := range cpus {
		if _, ok := c.CPU[cpu]; !ok {
			return c, fmt.Errorf("probe: /proc/stat has no line of cpu%d", cpu)
		}
	}
	paths := []string{"sys/fs/cgroup/cpu/cpu.stat", "sys/fs/cgroup/cpu,cpuacct/cpu.stat"}
	if V2(r) {
		paths = []string{"sys/fs/cgroup/cpu.stat"}
	}
	for _, p := range paths {
		s, err := r.read(p)
		if err != nil {
			continue
		}
		for _, line := range strings.Split(s, "\n") {
			k, v, _ := strings.Cut(line, " ")
			n, err := strconv.ParseUint(strings.TrimSpace(v), 10, 64)
			if err != nil {
				continue
			}
			switch k {
			case "nr_periods":
				c.Throttle.Periods = n
			case "nr_throttled":
				c.Throttle.Throttled, c.Throttle.Known = n, true
			case "throttled_usec":
				c.Throttle.ThrottledNS = n * 1000
			case "throttled_time":
				c.Throttle.ThrottledNS = n
			}
		}
		break
	}
	mem, err := meminfo(r)
	if err != nil {
		return c, err
	}
	c.SwapUsedKB = mem["SwapTotal"] - mem["SwapFree"]
	return c, nil
}

// Steal is the share of cpus' time from before to after that the
// hypervisor stole: the sum of their steal over the sum of their time.
func Steal(before, after Counters, cpus []int) (float64, error) {
	var steal, total uint64
	for _, c := range cpus {
		b, ok1 := before.CPU[c]
		a, ok2 := after.CPU[c]
		if !ok1 || !ok2 || a.Total < b.Total || a.Steal < b.Steal {
			return 0, fmt.Errorf("probe: no times of cpu%d before and after, or times that go back", c)
		}
		steal += a.Steal - b.Steal
		total += a.Total - b.Total
	}
	if total == 0 {
		return 0, nil
	}
	return float64(steal) / float64(total), nil
}

// Throttled reports whether the cgroup's nr_throttled rose from before to
// after; it is an error when the cgroup does not count throttling.
func Throttled(before, after Counters) (bool, error) {
	if !before.Throttle.Known || !after.Throttle.Known {
		return false, fmt.Errorf("probe: the cgroup's cpu.stat has no nr_throttled")
	}
	return after.Throttle.Throttled > before.Throttle.Throttled, nil
}

// SwapUsed reports whether swap in use rose from before to after.
func SwapUsed(before, after Counters) bool { return after.SwapUsedKB > before.SwapUsedKB }

// Proc is what the driver reads of the server's process.
type Proc struct {
	PID      int    `json:"pid"`
	Start    uint64 `json:"start_ticks"` // since boot, in clock ticks: with the PID, the process's identity
	MajFlt   uint64 `json:"majflt"`
	CPUTicks uint64 `json:"cpu_ticks"` // user and system time of all its threads
	VmSwapKB int64  `json:"vm_swap_kb"`
	Affinity []int  `json:"affinity"` // the union over its threads of Cpus_allowed_list
	Pinned   bool   `json:"pinned"`   // every thread has the same Cpus_allowed_list
}

// TicksPerSecond is the kernel's USER_HZ, the unit of /proc/<pid>/stat's
// times, 100 on Linux on x86-64 and arm64.
const TicksPerSecond = 100

// ReadProc reads /proc/<pid>/stat, status and its threads' status.
func ReadProc(r Root, pid int) (Proc, error) {
	p := Proc{PID: pid}
	stat, err := r.read(fmt.Sprintf("proc/%d/stat", pid))
	if err != nil {
		return p, err
	}
	i := strings.LastIndexByte(stat, ')')
	if i < 0 {
		return p, fmt.Errorf("probe: /proc/%d/stat: no command", pid)
	}
	f := strings.Fields(stat[i+1:]) // from field 3, the state
	if len(f) < 20 {
		return p, fmt.Errorf("probe: /proc/%d/stat: %d fields", pid, len(f)+2)
	}
	var vals [4]uint64
	for j, field := range []int{12, 14, 15, 22} {
		if vals[j], err = strconv.ParseUint(f[field-3], 10, 64); err != nil {
			return p, fmt.Errorf("probe: /proc/%d/stat field %d: %w", pid, field, err)
		}
	}
	p.MajFlt, p.CPUTicks, p.Start = vals[0], vals[1]+vals[2], vals[3]
	status, err := r.read(fmt.Sprintf("proc/%d/status", pid))
	if err != nil {
		return p, err
	}
	for _, line := range strings.Split(status, "\n") {
		if v, ok := strings.CutPrefix(line, "VmSwap:"); ok {
			if p.VmSwapKB, err = strconv.ParseInt(strings.Fields(v)[0], 10, 64); err != nil {
				return p, err
			}
		}
	}
	tasks, err := os.ReadDir(r.path(fmt.Sprintf("proc/%d/task", pid)))
	if err != nil {
		return p, err
	}
	union := map[int]bool{}
	var first string
	p.Pinned = true
	for i, t := range tasks {
		s, err := r.read(filepath.Join(fmt.Sprintf("proc/%d/task", pid), t.Name(), "status"))
		if err != nil {
			continue // the thread ended
		}
		for _, line := range strings.Split(s, "\n") {
			v, ok := strings.CutPrefix(line, "Cpus_allowed_list:")
			if !ok {
				continue
			}
			v = strings.TrimSpace(v)
			if i == 0 {
				first = v
			} else if v != first {
				p.Pinned = false
			}
			cpus, err := ParseList(v)
			if err != nil {
				return p, err
			}
			for _, c := range cpus {
				union[c] = true
			}
		}
	}
	for c := range union {
		p.Affinity = append(p.Affinity, c)
	}
	slices.Sort(p.Affinity)
	return p, nil
}

// Same reports whether p and q are one process: the same PID and start
// time. A server that is not the process of its configuration's first run
// restarted.
func (p Proc) Same(q Proc) bool { return p.PID == q.PID && p.Start == q.Start }

// Idle is the driver's wait before a warm-up: it reads the process's CPU
// time every window until it used less than below vCPUs over the window,
// for at most limit, and returns the time it waited and whether the
// process went idle.
func Idle(r Root, pid int, below float64, window, limit time.Duration) (time.Duration, bool, error) {
	start := time.Now()
	prev, err := ReadProc(r, pid)
	if err != nil {
		return 0, false, err
	}
	for time.Since(start) < limit {
		t0 := time.Now()
		time.Sleep(window)
		cur, err := ReadProc(r, pid)
		if err != nil {
			return time.Since(start), false, err
		}
		used := float64(cur.CPUTicks-prev.CPUTicks) / TicksPerSecond / time.Since(t0).Seconds()
		if used < below {
			return time.Since(start), true, nil
		}
		prev = cur
	}
	return time.Since(start), false, nil
}
