package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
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

// README.md shows the summary of a candidate that improves 17 of 40 queries
// and fails for the 8 whose relevant document it moves from rank 1 to rank 4
// or out of the top 10. Of a query's top 10, the qrels judge all but the last
// document and one that takes the place of the relevant one.
func TestREADMEShowsTheSummary(t *testing.T) {
	var qrels, serving, candidate strings.Builder
	top := func(w *strings.Builder, qid, rank int, last string) {
		docs := []string{"d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9"}
		if rank == 0 {
			docs = append(docs, "new", last)
		} else {
			docs = append(slices.Insert(docs, rank-1, "d1"), last)
		}
		for i, d := range docs {
			fmt.Fprintf(w, "q%d Q0 %s %d %d t\n", qid, d, i+1, 10-i)
		}
	}
	for q := 1; q <= 40; q++ {
		fmt.Fprintf(&qrels, "q%d 0 d1 1\n", q)
		for d := 2; d <= 9; d++ {
			fmt.Fprintf(&qrels, "q%d 0 d%d 0\n", q, d)
		}
		before, after := 1, 1
		switch {
		case q <= 3:
			after = 0
		case q <= 8:
			after = 4
		case q == 9:
			before = 3
		case q <= 25:
			before, after = 3, 2
		}
		top(&serving, q, before, "u1")
		top(&candidate, q, after, "u2")
	}
	code, _, summary := gateRun(t, files(t, map[string]string{"qrels": qrels.String(), "baseline": serving.String(), "candidate": candidate.String()}))
	if code != 2 {
		t.Fatalf("exit %d", code)
	}
	showsSummary(t, "README.md", summary)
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
	values := map[string]string{"k": fmt.Sprint(d.k), "worst": fmt.Sprint(d.worst), "drop": fmt.Sprint(d.drop), "min-change": fmt.Sprint(d.minChange)}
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
