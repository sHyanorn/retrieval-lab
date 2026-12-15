package probe

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
)

// tree writes files under a temporary root.
func tree(t *testing.T, files map[string]string) Root {
	t.Helper()
	dir := t.TempDir()
	for name, body := range files {
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return Root(dir)
}

const cpuinfo = `processor	: 0
model name	: AMD EPYC 9655P 96-Core Processor
microcode	: 0xb101021
flags		: sse2 fpu avx2
processor	: 1
model name	: AMD EPYC 9655P 96-Core Processor
microcode	: 0xb101021
flags		: sse2 fpu avx2
`

const meminfo1 = "MemTotal:       131072000 kB\nMemFree:        1000 kB\nSwapTotal:       2048 kB\nSwapFree:        2048 kB\n"

// pod writes a pod's tree: cgroup v2 or v1, 20 vCPUs, cpu0..19, whose SMT
// siblings are i and i+10 when pairs is set, and alone otherwise.
func pod(t *testing.T, v2, pairs bool, stat, cpuStat string) Root {
	files := map[string]string{
		"proc/cpuinfo":                    cpuinfo,
		"proc/meminfo":                    meminfo1,
		"proc/stat":                       stat,
		"proc/sys/kernel/osrelease":       "6.8.0-60-generic\n",
		"proc/sys/kernel/random/boot_id":  "b0b0\n",
		"sys/devices/system/cpu/online":   "0-191\n",
		"sys/class/dmi/id/product_serial": "",
	}
	for i := range 20 {
		sib := []int{i}
		if pairs {
			sib = []int{i % 10, i%10 + 10}
		}
		files["sys/devices/system/cpu/cpu"+itoa(i)+"/topology/thread_siblings_list"] = FormatList(sib) + "\n"
	}
	if v2 {
		files["sys/fs/cgroup/cgroup.controllers"] = "cpuset cpu memory\n"
		files["sys/fs/cgroup/cpu.max"] = "max 100000\n"
		files["sys/fs/cgroup/memory.max"] = "256000000000\n"
		files["sys/fs/cgroup/cpuset.cpus.effective"] = "0-19\n"
		files["sys/fs/cgroup/cpu.stat"] = cpuStat
	} else {
		files["sys/fs/cgroup/cpu/cpu.cfs_quota_us"] = "-1\n"
		files["sys/fs/cgroup/cpu/cpu.cfs_period_us"] = "100000\n"
		files["sys/fs/cgroup/cpuset/cpuset.cpus"] = "0-19\n"
		files["sys/fs/cgroup/cpu/cpu.stat"] = cpuStat
	}
	return tree(t, files)
}

func itoa(i int) string { return FormatList([]int{i}) }

func procStat(steal0, steal1 int) string {
	return "cpu  1 2 3 4 5 6 7 8 9 10\n" +
		"cpu0 100 0 50 800 10 0 5 " + itoa(steal0) + " 70 0\n" +
		"cpu1 200 0 50 700 10 0 5 " + itoa(steal1) + " 0 0\n" +
		"intr 1 2 3\nbtime 1797168498\n"
}

func cpus(n int) []int {
	var out []int
	for i := range n {
		out = append(out, i)
	}
	return out
}

func TestMachine(t *testing.T) {
	for _, v2 := range []bool{true, false} {
		r := pod(t, v2, true, procStat(0, 0), "")
		m, err := ReadMachine(r, cpus(20))
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256([]byte("avx2 fpu sse2"))
		if m.CPUModel != "AMD EPYC 9655P 96-Core Processor" || m.FlagsSHA256 != hex.EncodeToString(sum[:]) || m.Kernel != "6.8.0-60-generic" ||
			m.MemTotalKB != 131072000 || m.SwapTotalKB != 2048 || m.Siblings[13] != "3,13" {
			t.Fatalf("v2=%v: %+v", v2, m)
		}
		want := map[string]string{"boot_id": "b0b0", "btime": "1797168498", "cpus_online": "0-191", "microcode": "0xb101021"}
		for k, v := range want {
			if m.Host[k] != v {
				t.Errorf("v2=%v: host %s = %q, want %q", v2, k, m.Host[k], v)
			}
		}
		if _, ok := m.Host["dmi_product_serial"]; ok {
			t.Errorf("an empty identifier was recorded")
		}
		wantVersion, limit := 1, "cpu.cfs_quota_us"
		if v2 {
			wantVersion, limit = 2, "cpu.max"
		}
		if m.Cgroup.Version != wantVersion || m.Cgroup.Limits[limit] == "" || m.Cgroup.Cpuset != "0-19" {
			t.Errorf("v2=%v: cgroup %+v", v2, m.Cgroup)
		}
		if !m.SameTopology(m) {
			t.Error("a record differs from itself")
		}
		o := m
		o.Siblings = map[int]string{}
		for k, v := range m.Siblings {
			o.Siblings[k] = v
		}
		o.Siblings[3] = "3"
		if m.SameTopology(o) {
			t.Error("a change of siblings was not seen")
		}
	}
}

func TestAssign(t *testing.T) {
	m, err := ReadMachine(pod(t, true, true, procStat(0, 0), ""), cpus(20))
	if err != nil {
		t.Fatal(err)
	}
	a, err := Assign(m)
	if err != nil {
		t.Fatal(err)
	}
	if !a.Pairs || !slices.Equal(a.Server, []int{0, 1, 2, 3, 10, 11, 12, 13}) || !slices.Equal(a.Load, []int{4, 5, 6, 7, 14, 15, 16, 17}) || a.Probe != 8 {
		t.Fatalf("with pairs: %+v", a)
	}
	m, err = ReadMachine(pod(t, false, false, procStat(0, 0), ""), cpus(20))
	if err != nil {
		t.Fatal(err)
	}
	if a, err = Assign(m); err != nil || a.Pairs || !slices.Equal(a.Server, cpus(8)) || !slices.Equal(a.Load, cpus(16)[8:]) || a.Probe != 16 {
		t.Fatalf("without pairs: %+v (%v)", a, err)
	}
	m4 := m
	m4.CPUs = cpus(4)
	if a, err = AssignSizes(m4, 1, 2); err != nil || !slices.Equal(a.Server, []int{0}) || !slices.Equal(a.Load, []int{1, 2}) || a.Probe != 3 {
		t.Fatalf("1, 2 and 1 of 4: %+v (%v)", a, err)
	}
	m.CPUs = cpus(16)
	if _, err := Assign(m); err == nil {
		t.Fatal("16 vCPUs assigned")
	}
}

func TestCounters(t *testing.T) {
	for _, tc := range []struct {
		v2                  bool
		before, after       string
		throttled, knownToo bool
	}{
		{true, "usage_usec 5\nnr_periods 10\nnr_throttled 2\nthrottled_usec 7\n", "usage_usec 9\nnr_periods 20\nnr_throttled 3\nthrottled_usec 9\n", true, true},
		{false, "nr_periods 10\nnr_throttled 2\nthrottled_time 7000\n", "nr_periods 20\nnr_throttled 2\nthrottled_time 7000\n", false, true},
		{true, "usage_usec 5\n", "usage_usec 9\n", false, false},
	} {
		b, err := ReadCounters(pod(t, tc.v2, false, procStat(10, 0), tc.before), []int{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		a, err := ReadCounters(pod(t, tc.v2, false, procStat(30, 0), tc.after), []int{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		// cpu0's total rises by 20, all steal; cpu1's not at all.
		if s, err := Steal(b, a, []int{0, 1}); err != nil || s != 1 {
			t.Errorf("steal %v (%v)", s, err)
		}
		th, err := Throttled(b, a)
		if (err == nil) != tc.knownToo || th != tc.throttled {
			t.Errorf("v2=%v: throttled %v (%v)", tc.v2, th, err)
		}
		if tc.v2 && tc.knownToo && a.Throttle.ThrottledNS != 9000 {
			t.Errorf("throttled time %d ns", a.Throttle.ThrottledNS)
		}
		if a.CPU[0].Total != 100+50+800+10+5+30 || SwapUsed(b, a) {
			t.Errorf("counters %+v", a)
		}
	}
	if _, err := ReadCounters(pod(t, true, false, procStat(0, 0), ""), []int{0, 5}); err == nil {
		t.Error("a missing vCPU was read")
	}
}

func TestProc(t *testing.T) {
	stat := "4242 (serve (x) y) S 1 4242 4242 0 -1 4194560 900 0 17 0 250 50 0 0 20 0 9 0 123456 100000 2000 18446744073709551615\n"
	r := tree(t, map[string]string{
		"proc/4242/stat":             stat,
		"proc/4242/status":           "Name:\tserve\nVmSwap:\t      12 kB\n",
		"proc/4242/task/4242/status": "Cpus_allowed_list:\t0-3\n",
		"proc/4242/task/4243/status": "Cpus_allowed_list:\t0-3\n",
		"proc/4242/task/4250/status": "Cpus_allowed_list:\t0-7\n",
	})
	p, err := ReadProc(r, 4242)
	if err != nil {
		t.Fatal(err)
	}
	if p.MajFlt != 17 || p.CPUTicks != 300 || p.Start != 123456 || p.VmSwapKB != 12 || p.Pinned || !slices.Equal(p.Affinity, cpus(8)) {
		t.Fatalf("%+v", p)
	}
	q := p
	q.Start++
	if !p.Same(p) || p.Same(q) {
		t.Fatal("Same")
	}
}

func TestLists(t *testing.T) {
	for _, s := range []string{"0-3,8,10-11", "5", "0,2,4"} {
		l, err := ParseList(s)
		if err != nil || FormatList(l) != s {
			t.Errorf("%q: %v %v", s, l, err)
		}
	}
	for _, s := range []string{"3-1", "1,1", "a"} {
		if _, err := ParseList(s); err == nil {
			t.Errorf("%q parsed", s)
		}
	}
}

func TestNoise(t *testing.T) {
	if ref, err := Reference([]float64{3, 1, 2}); err != nil || ref != 2 {
		t.Errorf("reference %v", ref)
	}
	if !Flagged(111, 100, CPUThreshold) || Flagged(110, 100, CPUThreshold) {
		t.Error("CPU flag at 10%")
	}
	if ok, err := Steady([]float64{100, 105, 96}, CPUThreshold); err != nil || !ok {
		t.Error("runs within 5% not steady")
	}
	if ok, err := Steady([]float64{100, 105.5, 100}, CPUThreshold); err != nil || ok {
		t.Error("a run 5.5% above steady")
	}
	if ok, err := Steady([]float64{100, 107, 93}, MemoryThreshold); err != nil || !ok {
		t.Error("runs within 7.5% not steady for memory")
	}
}

// TestLive runs the probes on this machine.
func TestLive(t *testing.T) {
	aff, err := Affinity(0)
	if err != nil || len(aff) == 0 {
		t.Fatalf("affinity %v (%v)", aff, err)
	}
	if _, err := ReadMachine("/", aff); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadCounters("/", aff); err != nil {
		t.Fatal(err)
	}
	p, err := ReadProc("/", os.Getpid())
	if err != nil || p.Start == 0 {
		t.Fatalf("%+v (%v)", p, err)
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	var after [2][]int
	var mu sync.Mutex
	first, second, err := CPUProbe(aff, 1<<16, func(i, pass int) { mu.Lock(); after[pass] = append(after[pass], i); mu.Unlock() })
	if runtime.GOMAXPROCS(0) != 1 {
		t.Fatal("CPUProbe left GOMAXPROCS changed")
	}
	if err != nil || len(first) != len(aff) || len(second) != len(aff) || slices.Min(first) <= 0 || slices.Min(second) <= 0 {
		t.Fatalf("CPU probe %v %v (%v)", first, second, err)
	}
	if len(after[0]) != len(aff) || len(after[1]) != len(aff) {
		t.Fatalf("after each pass: %v", after)
	}
	ns, err := Chase(aff[0], 8<<20, 50*time.Millisecond)
	if err != nil || ns <= 0 {
		t.Fatalf("chase %v (%v)", ns, err)
	}
	stop := make(chan struct{})
	time.AfterFunc(30*time.Millisecond, func() { close(stop) })
	s, err := Stall(aff[0], stop)
	if err != nil || s.Sleeps == 0 {
		t.Fatalf("stall %+v (%v)", s, err)
	}
	done := make(chan []int)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if err := SetAffinity(aff[:1]); err != nil {
			t.Error(err)
		}
		got, err := Affinity(0)
		if err != nil {
			t.Error(err)
		}
		done <- got
	}()
	if got := <-done; !slices.Equal(got, aff[:1]) {
		t.Fatalf("pinned to %v, want %v", got, aff[:1])
	}
}

// TestCPUState reads a tree with one vCPU's files and none of another's:
// what is missing is null.
func TestCPUState(t *testing.T) {
	root := t.TempDir()
	for p, v := range map[string]string{
		"cpufreq/scaling_cur_freq": "3100000", "cpufreq/scaling_driver": "acpi-cpufreq", "cpufreq/scaling_governor": "performance",
		"cpuidle/state0/name": "POLL", "cpuidle/state0/time": "12", "cpuidle/state0/usage": "3",
		"cpuidle/state1/name": "C1", "cpuidle/state1/time": "x",
	} {
		path := filepath.Join(root, "sys/devices/system/cpu/cpu2", p)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(v+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for name, c := range map[string]struct {
		got  any
		want string
	}{
		"state": {ReadCPUState(Root(root), []int{2, 3}), `[{"cpu":2,"scaling_cur_freq_khz":3100000,` +
			`"cpuidle":[{"name":"POLL","time_us":12,"usage":3},{"name":"C1","time_us":null,"usage":null}]},` +
			`{"cpu":3,"scaling_cur_freq_khz":null,"cpuidle":null}]`},
		"policy": {ReadCPUPolicy(Root(root), []int{2, 3}), `[{"cpu":2,"scaling_driver":"acpi-cpufreq","scaling_governor":"performance"},` +
			`{"cpu":3,"scaling_driver":null,"scaling_governor":null}]`},
	} {
		b, err := json.Marshal(c.got)
		if err != nil {
			t.Fatal(err)
		}
		if string(b) != c.want {
			t.Errorf("%s: got  %s\nwant %s", name, b, c.want)
		}
	}
}
