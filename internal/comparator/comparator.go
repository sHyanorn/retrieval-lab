// Package comparator holds the rules of D060 and D061 that the round's
// driver carries out when it runs the comparators: the commands of the
// Lucene and faiss harnesses, pinned with taskset and with their heap and
// thread settings; the builds of each comparator, seeded 1, 2 and 3 where
// the system takes a seed; Lucene's BM25 searches at the top 1000 and the
// top 100; and the check, after each run, that every thread of a process
// such as Qdrant's server kept the vCPUs it was pinned to.
package comparator

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// Seeds are the level seeds of the three builds of Lucene and faiss.
var Seeds = []int64{1, 2, 3}

// BuildThreads is the number of threads a build runs on, as this system's
// graphs are built on 8 inserting goroutines: Lucene's adding threads and
// merge workers, faiss's OpenMP threads.
const BuildThreads = 8

// LuceneHeap is the JVM's heap, fixed by -Xms and -Xmx (D060).
const LuceneHeap = "16g"

// BM25K are the depths of Lucene's BM25 searches: the top 1000, which the
// hybrid tier fuses, and the top 100.
var BM25K = []int{1000, 100}

// Codes are the codes of each system's builds; faiss calls its int8 index
// sq8.
var Codes = map[string][]string{
	"lucene": {"float32", "int8"},
	"faiss":  {"flat", "sq8", "binary"},
	"qdrant": {"float32", "int8", "binary"},
}

// Tools locates the harnesses and what runs them.
type Tools struct {
	Java   string // a JDK 21 java
	Jar    string // Anserini 2.3.0's fat jar
	Lucene string // comparators/lucene/Harness.java
	Python string // the Python of comparators/faiss's environment
	Faiss  string // comparators/faiss/harness.py
}

// Build is one build of a comparator.
type Build struct {
	System string // lucene, faiss or qdrant
	Code   string
	Seed   int64 // the level seed; 0 for Qdrant, whose levels take none
	N      int   // the build's number, 1 to 3
}

// Name is the build's directory or index name, such as lucene-int8-s2, or
// qdrant-int8-b2 for Qdrant's second build.
func (b Build) Name() string {
	if b.Seed == 0 {
		return fmt.Sprintf("%s-%s-b%d", b.System, b.Code, b.N)
	}
	return fmt.Sprintf("%s-%s-s%d", b.System, b.Code, b.Seed)
}

// Builds returns the three builds of system's code: seeds 1, 2 and 3 for
// Lucene and faiss, and for Qdrant three builds from the same input.
func Builds(system, code string) ([]Build, error) {
	codes, ok := Codes[system]
	if !ok {
		return nil, fmt.Errorf("system %q: want lucene, faiss or qdrant", system)
	}
	if !slices.Contains(codes, code) {
		return nil, fmt.Errorf("%s has no code %q: want one of %v", system, code, codes)
	}
	out := make([]Build, len(Seeds))
	for i, s := range Seeds {
		out[i] = Build{System: system, Code: code, Seed: s, N: i + 1}
		if system == "qdrant" {
			out[i].Seed = 0
		}
	}
	return out, nil
}

// CPUList formats cpus as taskset and Cpus_allowed_list write them,
// ascending, comma-separated.
func CPUList(cpus []int) string {
	s := slices.Compact(slices.Sorted(slices.Values(cpus)))
	parts := make([]string, len(s))
	for i, c := range s {
		parts[i] = strconv.Itoa(c)
	}
	return strings.Join(parts, ",")
}

// Pinned returns the command name args run by taskset on cpus.
func Pinned(cpus []int, name string, args ...string) (*exec.Cmd, error) {
	if len(cpus) == 0 {
		return nil, fmt.Errorf("no vCPUs to pin %s to", name)
	}
	return exec.Command("taskset", append([]string{"-c", CPUList(cpus), name}, args...)...), nil
}

// LuceneCmd returns the Lucene harness run with args, pinned to cpus, its
// heap fixed at LuceneHeap, with the JVM flags of Anserini's bin/run.sh.
func (t Tools) LuceneCmd(cpus []int, args ...string) (*exec.Cmd, error) {
	jvm := []string{"-cp", t.Jar, "-Xms" + LuceneHeap, "-Xmx" + LuceneHeap,
		"--add-modules", "jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED", t.Lucene}
	return Pinned(cpus, t.Java, append(jvm, args...)...)
}

// FaissCmd returns the faiss harness run with args, pinned to cpus, with
// OpenMP limited to len(cpus) threads and OpenBLAS to one (a search sets
// OpenMP to one thread itself).
func (t Tools) FaissCmd(cpus []int, args ...string) (*exec.Cmd, error) {
	c, err := Pinned(cpus, t.Python, append([]string{"-I", t.Faiss}, args...)...)
	if err != nil {
		return nil, err
	}
	c.Env = append(os.Environ(), "OMP_NUM_THREADS="+strconv.Itoa(len(cpus)), "OPENBLAS_NUM_THREADS=1")
	return c, nil
}

// LuceneBuildArgs are the harness's arguments for build b of the build
// directory dir into out: BuildThreads adding threads and as many merge
// workers (D061).
func LuceneBuildArgs(b Build, dir, out string) []string {
	n := strconv.Itoa(BuildThreads)
	return []string{"index-hnsw", "--build", dir, "--kind", b.Code, "--seed", strconv.FormatInt(b.Seed, 10),
		"--threads", n, "--merge-workers", n, "--out", out}
}

// FaissBuildArgs are the harness's arguments for build b of the build
// directory dir into the index file out, on BuildThreads OpenMP threads.
func FaissBuildArgs(b Build, dir, out string) []string {
	return []string{"build", "--build", dir, "--kind", b.Code, "--seed", strconv.FormatInt(b.Seed, 10),
		"--threads", strconv.Itoa(BuildThreads), "--out", out}
}

// LuceneBM25Args are the harness's arguments for each search of BM25K over
// index, the BEIR dataset data and the queries of qids (all test queries
// if empty), each into out/k<K>.
func LuceneBM25Args(index, data, qids, out string) [][]string {
	var all [][]string
	for _, k := range BM25K {
		a := []string{"search-bm25", "--index", index, "--data", data, "--k", strconv.Itoa(k), "--out", filepath.Join(out, "k"+strconv.Itoa(k))}
		if qids != "" {
			a = append(a, "--qids", qids)
		}
		all = append(all, a)
	}
	return all
}

// CheckAffinity checks that the process pid and every one of its threads
// may run on exactly cpus, as /proc's Cpus_allowed_list gives them. Run it
// after each run of a pinned server: a thread that left its vCPUs makes the
// run's pinning void.
func CheckAffinity(pid int, cpus []int) error { return checkAffinity("/proc", pid, cpus) }

func checkAffinity(proc string, pid int, cpus []int) error {
	want := CPUList(cpus)
	tasks, err := filepath.Glob(filepath.Join(proc, strconv.Itoa(pid), "task", "*", "status"))
	if err != nil {
		return err
	}
	if len(tasks) == 0 {
		return fmt.Errorf("process %d: no threads under %s", pid, proc)
	}
	for _, p := range tasks {
		got, err := allowed(p)
		if os.IsNotExist(err) {
			continue // the thread ended
		}
		if err != nil {
			return err
		}
		if got != want {
			return fmt.Errorf("%s: Cpus_allowed_list %s, want %s", p, got, want)
		}
	}
	return nil
}

// allowed reads a status file's Cpus_allowed_list as CPUList writes it.
func allowed(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	for line := range strings.Lines(string(b)) {
		v, ok := strings.CutPrefix(line, "Cpus_allowed_list:")
		if !ok {
			continue
		}
		cpus, err := ParseCPUList(strings.TrimSpace(v))
		if err != nil {
			return "", fmt.Errorf("%s: %w", path, err)
		}
		return CPUList(cpus), nil
	}
	return "", fmt.Errorf("%s: no Cpus_allowed_list", path)
}

// ParseCPUList reads a list such as 0-3,8,10-11.
func ParseCPUList(s string) ([]int, error) {
	var out []int
	for part := range strings.SplitSeq(s, ",") {
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(lo)
		if err != nil {
			return nil, fmt.Errorf("CPU list %q: %w", s, err)
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(hi); err != nil {
				return nil, fmt.Errorf("CPU list %q: %w", s, err)
			}
		}
		if b < a {
			return nil, fmt.Errorf("CPU list %q: range %s", s, part)
		}
		for c := a; c <= b; c++ {
			out = append(out, c)
		}
	}
	return out, nil
}
