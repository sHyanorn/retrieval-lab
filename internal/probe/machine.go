// Package probe reads what the serving protocol records of a pod and checks
// around each run (docs/BENCHMARKS.md, Serving protocol, Machine, Noise and
// Invalid runs): the machine record, the vCPUs of the server, the load
// generator and the probes, the counters read before and after a run, and
// the noise probes' workloads.
//
// Files are read under a root directory, "/" on a pod, so that tests can
// give a tree of their own. cgroup v2 is read when the root holds
// sys/fs/cgroup/cgroup.controllers, and v1 otherwise.
package probe

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// Root is where the files are read from.
type Root string

func (r Root) path(p string) string { return filepath.Join(string(r), p) }

func (r Root) read(p string) (string, error) {
	b, err := os.ReadFile(r.path(p))
	return strings.TrimSpace(string(b)), err
}

// optional reads p, or returns "" if it does not exist or cannot be read:
// a host identifier or a limit that this pod does not expose.
func (r Root) optional(p string) string {
	s, err := r.read(p)
	if err != nil {
		return ""
	}
	return s
}

// Cgroup is the version of the cgroup hierarchy and the limits a pod
// records: under v2 cpu.max and memory.max; under v1 the CFS quota and
// period and the memory limit. A file that is absent reads "".
type Cgroup struct {
	Version int               `json:"version"`
	Limits  map[string]string `json:"limits"`
	Cpuset  string            `json:"cpuset"` // the cgroup's effective cpuset
}

// Machine is the record a pod makes at start (Machine).
type Machine struct {
	CPUModel    string            `json:"cpu_model"`
	FlagsSHA256 string            `json:"cpu_flags_sha256"` // of the first processor's flags, sorted and joined by spaces, as step 6 recorded them
	CPUs        []int             `json:"cpus"`             // the vCPUs this process may run on
	Siblings    map[int]string    `json:"thread_siblings"`  // thread_siblings_list of each of CPUs
	Cgroup      Cgroup            `json:"cgroup"`
	Kernel      string            `json:"kernel"`
	MemTotalKB  int64             `json:"mem_total_kb"`
	SwapTotalKB int64             `json:"swap_total_kb"`
	Host        map[string]string `json:"host"` // every identifier of the host this pod can read
}

// hostFiles are the files that may identify the host: the kernel's boot ID
// and boot time are the host's, shared by its containers; the DMI and
// device-tree identifiers are the machine's where they are readable; the
// online CPUs and the microcode describe the host's processors.
var hostFiles = map[string]string{
	"boot_id":            "proc/sys/kernel/random/boot_id",
	"dmi_product_uuid":   "sys/class/dmi/id/product_uuid",
	"dmi_product_serial": "sys/class/dmi/id/product_serial",
	"dmi_board_serial":   "sys/class/dmi/id/board_serial",
	"dmi_chassis_serial": "sys/class/dmi/id/chassis_serial",
	"dmi_product_name":   "sys/class/dmi/id/product_name",
	"dmi_sys_vendor":     "sys/class/dmi/id/sys_vendor",
	"dmi_board_name":     "sys/class/dmi/id/board_name",
	"dmi_bios_version":   "sys/class/dmi/id/bios_version",
	"devicetree_serial":  "sys/firmware/devicetree/base/serial-number",
	"cpus_online":        "sys/devices/system/cpu/online",
	"cpus_possible":      "sys/devices/system/cpu/possible",
	"hostname":           "proc/sys/kernel/hostname",
}

// ReadMachine reads the machine record under r; cpus is the vCPUs this
// process may run on (Affinity(0) on a pod).
func ReadMachine(r Root, cpus []int) (Machine, error) {
	m := Machine{CPUs: slices.Sorted(slices.Values(cpus)), Siblings: map[int]string{}, Host: map[string]string{}}
	info, err := r.read("proc/cpuinfo")
	if err != nil {
		return m, err
	}
	var microcode []string
	for _, line := range strings.Split(info, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		switch {
		case k == "model name" && m.CPUModel == "":
			m.CPUModel = v
		case k == "flags" && m.FlagsSHA256 == "":
			sum := sha256.Sum256([]byte(strings.Join(slices.Sorted(slices.Values(strings.Fields(v))), " ")))
			m.FlagsSHA256 = hex.EncodeToString(sum[:])
		case k == "microcode" && !slices.Contains(microcode, v):
			microcode = append(microcode, v)
		}
	}
	if m.CPUModel == "" || m.FlagsSHA256 == "" {
		return m, errors.New("probe: /proc/cpuinfo has no model name or flags")
	}
	if len(microcode) > 0 {
		m.Host["microcode"] = strings.Join(microcode, ",")
	}
	for _, c := range m.CPUs {
		s, err := r.read(fmt.Sprintf("sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c))
		if err != nil {
			return m, err
		}
		m.Siblings[c] = s
	}
	if m.Cgroup, err = readCgroup(r); err != nil {
		return m, err
	}
	if m.Kernel, err = r.read("proc/sys/kernel/osrelease"); err != nil {
		return m, err
	}
	mem, err := meminfo(r)
	if err != nil {
		return m, err
	}
	m.MemTotalKB, m.SwapTotalKB = mem["MemTotal"], mem["SwapTotal"]
	for k, p := range hostFiles {
		if v := r.optional(p); v != "" {
			m.Host[k] = v
		}
	}
	stat, err := r.read("proc/stat")
	if err != nil {
		return m, err
	}
	for _, line := range strings.Split(stat, "\n") {
		if v, ok := strings.CutPrefix(line, "btime "); ok {
			m.Host["btime"] = v
		}
	}
	return m, nil
}

// V2 reports whether r holds cgroup v2.
func V2(r Root) bool {
	_, err := os.Stat(r.path("sys/fs/cgroup/cgroup.controllers"))
	return err == nil
}

func readCgroup(r Root) (Cgroup, error) {
	c := Cgroup{Version: 1, Limits: map[string]string{}}
	files := map[string]string{
		"cpu.cfs_quota_us":      "sys/fs/cgroup/cpu/cpu.cfs_quota_us",
		"cpu.cfs_period_us":     "sys/fs/cgroup/cpu/cpu.cfs_period_us",
		"memory.limit_in_bytes": "sys/fs/cgroup/memory/memory.limit_in_bytes",
	}
	cpuset := "sys/fs/cgroup/cpuset/cpuset.effective_cpus"
	if V2(r) {
		c.Version = 2
		files = map[string]string{"cpu.max": "sys/fs/cgroup/cpu.max", "memory.max": "sys/fs/cgroup/memory.max", "memory.swap.max": "sys/fs/cgroup/memory.swap.max"}
		cpuset = "sys/fs/cgroup/cpuset.cpus.effective"
	}
	for k, p := range files {
		c.Limits[k] = r.optional(p)
	}
	c.Cpuset = r.optional(cpuset)
	if c.Cpuset == "" && c.Version == 1 {
		c.Cpuset = r.optional("sys/fs/cgroup/cpuset/cpuset.cpus")
	}
	return c, nil
}

func meminfo(r Root) (map[string]int64, error) {
	s, err := r.read("proc/meminfo")
	if err != nil {
		return nil, err
	}
	out := map[string]int64{}
	for _, line := range strings.Split(s, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		f := strings.Fields(v)
		if len(f) == 0 {
			continue
		}
		n, err := strconv.ParseInt(f[0], 10, 64)
		if err != nil {
			return nil, fmt.Errorf("probe: /proc/meminfo %s: %w", k, err)
		}
		out[k] = n
	}
	return out, nil
}

// SameTopology reports whether two records of one pod have the same CPU
// model, flags, vCPUs and SMT siblings: a change within a round makes its
// runs invalid.
func (m Machine) SameTopology(o Machine) bool {
	if m.CPUModel != o.CPUModel || m.FlagsSHA256 != o.FlagsSHA256 || !slices.Equal(m.CPUs, o.CPUs) || len(m.Siblings) != len(o.Siblings) {
		return false
	}
	for c, s := range m.Siblings {
		if o.Siblings[c] != s {
			return false
		}
	}
	return true
}

// ParseList reads a CPU list as the kernel writes one: "0-3,8,10-11".
func ParseList(s string) ([]int, error) {
	var out []int
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	for _, part := range strings.Split(strings.TrimSpace(s), ",") {
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(lo)
		if err != nil {
			return nil, fmt.Errorf("probe: CPU list %q: %w", s, err)
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(hi); err != nil || b < a {
				return nil, fmt.Errorf("probe: CPU list %q", s)
			}
		}
		for c := a; c <= b; c++ {
			out = append(out, c)
		}
	}
	slices.Sort(out)
	if len(slices.Compact(slices.Clone(out))) != len(out) {
		return nil, fmt.Errorf("probe: CPU list %q names a CPU twice", s)
	}
	return out, nil
}

// FormatList writes cpus as the kernel writes a CPU list.
func FormatList(cpus []int) string {
	c := slices.Sorted(slices.Values(cpus))
	var parts []string
	for i := 0; i < len(c); {
		j := i
		for j+1 < len(c) && c[j+1] == c[j]+1 {
			j++
		}
		if j > i {
			parts = append(parts, fmt.Sprintf("%d-%d", c[i], c[j]))
		} else {
			parts = append(parts, strconv.Itoa(c[i]))
		}
		i = j + 1
	}
	return strings.Join(parts, ",")
}
