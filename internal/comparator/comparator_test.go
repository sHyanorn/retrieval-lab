package comparator

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestBuilds(t *testing.T) {
	b, err := Builds("lucene", "int8")
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, x := range b {
		names = append(names, x.Name())
	}
	if !slices.Equal(names, []string{"lucene-int8-s1", "lucene-int8-s2", "lucene-int8-s3"}) {
		t.Errorf("lucene: %v", names)
	}
	q, err := Builds("qdrant", "binary")
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range q {
		if x.Seed != 0 || x.N != i+1 || x.Name() != "qdrant-binary-b"+string(rune('1'+i)) {
			t.Errorf("qdrant build %d: %+v %s", i, x, x.Name())
		}
	}
	if _, err := Builds("faiss", "int8"); err == nil {
		t.Error("faiss int8: no error; faiss calls it sq8")
	}
	if _, err := Builds("hnswlib", "float32"); err == nil {
		t.Error("an unknown system: no error")
	}
}

func TestCommands(t *testing.T) {
	tools := Tools{Java: "/j/java", Jar: "/a.jar", Lucene: "/c/Harness.java", Python: "/f/python", Faiss: "/c/harness.py"}
	c, err := tools.LuceneCmd([]int{9, 8}, "exact", "--index", "x")
	if err != nil {
		t.Fatal(err)
	}
	want := "taskset -c 8,9 /j/java -cp /a.jar -Xms16g -Xmx16g --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED /c/Harness.java exact --index x"
	if got := strings.Join(c.Args, " "); got != want {
		t.Errorf("lucene:\n got %s\nwant %s", got, want)
	}
	c, err = tools.FaissCmd([]int{1, 2, 3, 4, 5, 6, 7, 8}, FaissBuildArgs(Build{System: "faiss", Code: "sq8", Seed: 2, N: 2}, "/b", "/o/i")...)
	if err != nil {
		t.Fatal(err)
	}
	want = "taskset -c 1,2,3,4,5,6,7,8 /f/python -I /c/harness.py build --build /b --kind sq8 --seed 2 --threads 8 --out /o/i"
	if got := strings.Join(c.Args, " "); got != want {
		t.Errorf("faiss:\n got %s\nwant %s", got, want)
	}
	if !slices.Contains(c.Env, "OMP_NUM_THREADS=8") || !slices.Contains(c.Env, "OPENBLAS_NUM_THREADS=1") {
		t.Errorf("faiss env lacks the thread limits")
	}
	if _, err := Pinned(nil, "x"); err == nil {
		t.Error("no vCPUs: no error")
	}
	got := strings.Join(LuceneBuildArgs(Build{System: "lucene", Code: "float32", Seed: 3, N: 3}, "/b", "/o"), " ")
	if got != "index-hnsw --build /b --kind float32 --seed 3 --threads 8 --merge-workers 8 --out /o" {
		t.Errorf("lucene build: %s", got)
	}
	bm := LuceneBM25Args("/i", "/d", "", "/o")
	if len(bm) != 2 || strings.Join(bm[0], " ") != "search-bm25 --index /i --data /d --k 1000 --out /o/k1000" ||
		strings.Join(bm[1], " ") != "search-bm25 --index /i --data /d --k 100 --out /o/k100" {
		t.Errorf("bm25: %v", bm)
	}
	if bm := LuceneBM25Args("/i", "/d", "/q", "/o"); !slices.Equal(bm[0][len(bm[0])-2:], []string{"--qids", "/q"}) {
		t.Errorf("bm25 with qids: %v", bm[0])
	}
}

func TestCPUList(t *testing.T) {
	got, err := ParseCPUList("0-3,8,10-11")
	if err != nil || !slices.Equal(got, []int{0, 1, 2, 3, 8, 10, 11}) {
		t.Errorf("parse: %v %v", got, err)
	}
	if CPUList([]int{11, 3, 3, 0}) != "0,3,11" {
		t.Errorf("format: %s", CPUList([]int{11, 3, 3, 0}))
	}
	for _, bad := range []string{"", "a", "3-1", "1-"} {
		if _, err := ParseCPUList(bad); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
}

func TestCheckAffinity(t *testing.T) {
	proc := t.TempDir()
	thread := func(tid, list string) {
		d := filepath.Join(proc, "42", "task", tid)
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		status := "Name:\tqdrant\nCpus_allowed:\tff00\nCpus_allowed_list:\t" + list + "\nMems_allowed:\t1\n"
		if err := os.WriteFile(filepath.Join(d, "status"), []byte(status), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	thread("42", "8-15")
	thread("43", "8,9,10,11,12,13,14,15")
	cpus := []int{8, 9, 10, 11, 12, 13, 14, 15}
	if err := checkAffinity(proc, 42, cpus); err != nil {
		t.Errorf("pinned: %v", err)
	}
	thread("44", "0-31")
	if err := checkAffinity(proc, 42, cpus); err == nil || !strings.Contains(err.Error(), "44") {
		t.Errorf("a thread on every vCPU: %v", err)
	}
	if err := checkAffinity(proc, 7, cpus); err == nil {
		t.Error("no such process: no error")
	}
	// The process running the test may run somewhere: read it for real.
	self, err := allowed("/proc/self/status")
	if err != nil {
		t.Fatal(err)
	}
	mine, err := ParseCPUList(self)
	if err != nil {
		t.Fatal(err)
	}
	if err := CheckAffinity(os.Getpid(), mine); err != nil {
		t.Errorf("this process: %v", err)
	}
}
