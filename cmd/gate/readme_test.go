package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// document reads a document of the repository by its path from the root.
func document(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(path)))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// showsSummary requires the document's text block of the gate's summary to
// be want, byte for byte.
func showsSummary(t *testing.T, path, want string) {
	t.Helper()
	block := regexp.MustCompile("(?ms)^```text\n(gate: .*?)^```$").FindSubmatch(document(t, path))
	if block == nil {
		t.Fatalf("%s has no text block of the gate's summary", path)
	}
	if got := string(block[1]); got != want {
		t.Fatalf("%s shows\n%s\nthe gate prints\n%s", path, got, want)
	}
}

// README.md's example makes up a candidate that raises the mean and improves
// 25 of 40 queries, and that fails for the 8 whose right answer it loses. The
// example's last line runs the gate, here on the files that the lines before
// it wrote. With 5 or 4 such queries in place of 8 the last line of the summary
// is one that README.md shows below it.
func TestREADMEShowsTheSummary(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("README.md's example is for bash and zsh")
	}
	readme := string(document(t, "README.md"))
	example := regexp.MustCompile("(?ms)^```bash\n(top2.*?)^gate (.*?)\n```$").FindStringSubmatch(readme)
	if example == nil || strings.Count(example[1], " -le 8 ]") != 1 {
		t.Fatal("README.md has no example that writes the files, with 8 queries that lose their answer, and runs the gate")
	}
	for _, c := range []struct{ lost, code int }{{8, 2}, {5, 3}, {4, 0}} {
		dir := t.TempDir()
		write := exec.Command("bash", "-ec", strings.Replace(example[1], " -le 8 ]", fmt.Sprintf(" -le %d ]", c.lost), 1))
		write.Dir = dir
		if out, err := write.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		args := strings.Fields(example[2])
		for i := 1; i < len(args); i += 2 {
			args[i] = filepath.Join(dir, args[i])
		}
		var stdout, summary bytes.Buffer
		if code := gate(args, &stdout, &summary); code != c.code || stdout.Len() != 0 {
			t.Fatalf("%d queries lose their answer: exit %d, want %d; stdout %q, stderr %q", c.lost, code, c.code, stdout.String(), summary.String())
		}
		if c.lost == 8 {
			showsSummary(t, "README.md", summary.String())
			continue
		}
		lines := strings.Split(strings.TrimSpace(summary.String()), "\n")
		if last := lines[len(lines)-1]; !strings.Contains(readme, "\n"+last+"\n") {
			t.Errorf("%d queries lose their answer: README.md does not show the line\n%s", c.lost, last)
		}
	}
}

// docs/GATE.md shows the summary of TestOneBaselineAsBefore, which that test
// holds byte for byte.
func TestGateDocShowsTheSummary(t *testing.T) {
	want, err := os.ReadFile(filepath.Join("testdata", "one-baseline.txt"))
	if err != nil {
		t.Fatal(err)
	}
	showsSummary(t, "docs/GATE.md", string(want))
}

// docs/GATE.md's table of the flags lists those of gate -h, with the defaults
// of defaults().
func TestGateDocListsTheFlags(t *testing.T) {
	var help bytes.Buffer
	if code := gate([]string{"-h"}, &help, &help); code != 0 {
		t.Fatalf("exit %d", code)
	}
	d := defaults()
	values := map[string]string{"k": fmt.Sprint(d.k), "worst": fmt.Sprint(d.worst), "drop": fmt.Sprint(d.drop), "max-loss": d.maxLoss.text}
	want := map[string]string{}
	for _, m := range regexp.MustCompile(`(?m)^  -(\S+)`).FindAllStringSubmatch(help.String(), -1) {
		want[m[1]] = values[m[1]]
	}
	table := regexp.MustCompile(`(?m)^\| Flag \| Default \| Meaning \|\n(?:\|.*\n)+`).Find(document(t, "docs/GATE.md"))
	got := map[string]string{}
	for _, m := range regexp.MustCompile("(?m)^\\| `-(\\S+)` \\| `?([^|`]*?)`? \\|").FindAllSubmatch(table, -1) {
		got[string(m[1])] = string(m[2])
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("docs/GATE.md lists the flags and defaults\n%q\nthe gate has\n%q", got, want)
	}
}

// The keys of docs/GATE.md's table of the JSON report, each a word in
// backquotes, are the keys of the report at any depth.
func TestGateDocListsTheReportsKeys(t *testing.T) {
	table := regexp.MustCompile("(?m)^\\| Key \\| Value \\|\n(?:\\|.*\n)+").Find(document(t, "docs/GATE.md"))
	if table == nil {
		t.Fatal("docs/GATE.md has no table headed | Key | Value |")
	}
	var listed []string
	for _, m := range regexp.MustCompile("`([a-z_]+)`").FindAllSubmatch(table, -1) {
		listed = append(listed, string(m[1]))
	}
	slices.Sort(listed)
	listed = slices.Compact(listed)
	keys := jsonKeys(reflect.TypeFor[report](), nil)
	slices.Sort(keys)
	keys = slices.Compact(keys)
	for _, k := range keys {
		if _, ok := slices.BinarySearch(listed, k); !ok {
			t.Errorf("docs/GATE.md does not list the report's key %s", k)
		}
	}
	for _, k := range listed {
		if _, ok := slices.BinarySearch(keys, k); !ok {
			t.Errorf("docs/GATE.md lists %s, which the report does not hold", k)
		}
	}
}

// jsonKeys appends to keys the JSON keys of the fields of struct type typ
// and of the structs they hold.
func jsonKeys(typ reflect.Type, keys []string) []string {
	for f := range typ.Fields() {
		ft := f.Type
		for ft.Kind() == reflect.Pointer || ft.Kind() == reflect.Slice || ft.Kind() == reflect.Array {
			ft = ft.Elem()
		}
		if name, _, _ := strings.Cut(f.Tag.Get("json"), ","); name != "" {
			keys = append(keys, name)
		} else if !f.Anonymous {
			continue
		}
		if ft.Kind() == reflect.Struct {
			keys = jsonKeys(ft, keys)
		}
	}
	return keys
}
