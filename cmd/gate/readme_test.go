package main

import (
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// README.md shows the summary of TestOneBaselineAsBefore, which that test
// holds byte for byte, as its stderr example.
func TestREADMEShowsTheSummary(t *testing.T) {
	readme, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Fatal(err)
	}
	want, err := os.ReadFile(filepath.Join("testdata", "one-baseline.txt"))
	if err != nil {
		t.Fatal(err)
	}
	block := regexp.MustCompile("(?ms)^```text\n(gate: .*?)^```$").FindSubmatch(readme)
	if block == nil {
		t.Fatal("README.md has no text block of the gate's summary")
	}
	if got := block[1]; string(got) != string(want) {
		t.Fatalf("README.md shows\n%s\ntestdata/one-baseline.txt holds\n%s", got, want)
	}
}

// The keys of README.md's table of the JSON report, each a word in
// backquotes, are the keys of the report at any depth.
func TestREADMEListsTheReportsKeys(t *testing.T) {
	readme, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Fatal(err)
	}
	table := regexp.MustCompile("(?m)^\\| Key \\| Value \\|\n(?:\\|.*\n)+").Find(readme)
	if table == nil {
		t.Fatal("README.md has no table headed | Key | Value |")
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
			t.Errorf("README.md does not list the report's key %s", k)
		}
	}
	for _, k := range listed {
		if _, ok := slices.BinarySearch(keys, k); !ok {
			t.Errorf("README.md lists %s, which the report does not hold", k)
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
