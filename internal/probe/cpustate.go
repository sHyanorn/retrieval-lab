package probe

import (
	"fmt"
	"os"
	"strconv"
	"time"
)

// CPUReading is one reading of the CPU probe (D062): each vCPU's time on
// the first pass and on the second, the slowest of the second, which is
// the probe's figure, and the vCPUs' clock and idle states read just
// before the first pass, right after it and right after the second.
type CPUReading struct {
	CPUs             []int           `json:"cpus"`
	Rounds           int             `json:"rounds"`
	First            []time.Duration `json:"first_pass_ns"`
	Second           []time.Duration `json:"second_pass_ns"`
	Slowest          time.Duration   `json:"slowest_ns"`
	State            []CPUState      `json:"cpu_state"`
	StateAfterFirst  []CPUState      `json:"cpu_state_after_first_pass"`
	StateAfterSecond []CPUState      `json:"cpu_state_after_second_pass"`
}

// CPUState is what a vCPU's cpufreq and cpuidle files read at a reading
// of the CPU probe (D062). A file that cannot be read is null; no rule
// reads these values.
type CPUState struct {
	CPU     int         `json:"cpu"`
	FreqKHz *int64      `json:"scaling_cur_freq_khz"`
	Idle    []IdleState `json:"cpuidle"`
}

// CPUPolicy is a vCPU's cpufreq driver and governor, read once per round
// (D062); null when it cannot be read.
type CPUPolicy struct {
	CPU      int     `json:"cpu"`
	Driver   *string `json:"scaling_driver"`
	Governor *string `json:"scaling_governor"`
}

// IdleState is one of a vCPU's cpuidle states: its name, the time spent in
// it in microseconds and the times it was entered, since boot.
type IdleState struct {
	Name   *string `json:"name"`
	TimeUS *int64  `json:"time_us"`
	Usage  *int64  `json:"usage"`
}

// ReadCPUPolicy reads each of cpus' cpufreq driver and governor under r.
func ReadCPUPolicy(r Root, cpus []int) []CPUPolicy {
	out := make([]CPUPolicy, len(cpus))
	for i, c := range cpus {
		d := fmt.Sprintf("sys/devices/system/cpu/cpu%d/cpufreq/", c)
		out[i] = CPUPolicy{c, r.text(d + "scaling_driver"), r.text(d + "scaling_governor")}
	}
	return out
}

// ReadCPUState reads each of cpus' clock and idle states under r. It never
// fails.
func ReadCPUState(r Root, cpus []int) []CPUState {
	out := make([]CPUState, len(cpus))
	for i, c := range cpus {
		d := fmt.Sprintf("sys/devices/system/cpu/cpu%d/", c)
		out[i] = CPUState{CPU: c, FreqKHz: r.number(d + "cpufreq/scaling_cur_freq")}
		for k := 0; ; k++ {
			s := fmt.Sprintf("%scpuidle/state%d/", d, k)
			if _, err := os.Stat(r.path(s)); err != nil {
				break
			}
			out[i].Idle = append(out[i].Idle, IdleState{r.text(s + "name"), r.number(s + "time"), r.number(s + "usage")})
		}
	}
	return out
}

// text reads p, nil when it cannot.
func (r Root) text(p string) *string {
	s, err := r.read(p)
	if err != nil {
		return nil
	}
	return &s
}

// number reads p as an integer, nil when it cannot.
func (r Root) number(p string) *int64 {
	s := r.text(p)
	if s == nil {
		return nil
	}
	v, err := strconv.ParseInt(*s, 10, 64)
	if err != nil {
		return nil
	}
	return &v
}
