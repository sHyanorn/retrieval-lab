package main

import (
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"testing"
)

func info(rev, modified string) *debug.BuildInfo {
	b := &debug.BuildInfo{GoVersion: "go1.27.3"}
	if rev != "" {
		b.Settings = append(b.Settings, debug.BuildSetting{Key: "vcs.revision", Value: rev})
	}
	if modified != "" {
		b.Settings = append(b.Settings, debug.BuildSetting{Key: "vcs.modified", Value: modified})
	}
	return b
}

func TestCommitOf(t *testing.T) {
	builds, commit, err := commitOf(map[string]*debug.BuildInfo{"a": info("abc", "false"), "b": info("abc", "false")})
	if err != nil || commit != "abc" || builds["a"].Revision != "abc" || builds["b"].Go != "go1.27.3" {
		t.Fatalf("same commit: %v %q %v", builds, commit, err)
	}
	for name, tc := range map[string]struct {
		infos map[string]*debug.BuildInfo
		want  string
	}{
		"no revision": {map[string]*debug.BuildInfo{"a": info("", "")}, "no commit"},
		"modified":    {map[string]*debug.BuildInfo{"a": info("abc", "true")}, "uncommitted"},
		"no modified": {map[string]*debug.BuildInfo{"a": info("abc", "")}, "uncommitted"},
		"two commits": {map[string]*debug.BuildInfo{"a": info("abc", "false"), "b": info("def", "false")}, "another binary"},
	} {
		if _, _, err := commitOf(tc.infos); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
		}
	}
}

func TestValidateImage(t *testing.T) {
	plan := Plan{Out: "o", Probe: "p", ServeBin: "s", LoadBin: "l", Server: 1, LoadN: 1}
	if err := validate(plan); err == nil {
		t.Error("a plan without an image passed")
	}
	plan.Image = "runpod/base@sha256:00"
	if err := validate(plan); err != nil {
		t.Error(err)
	}
}

// TestValidateCEst: each configuration has exactly one source of its
// C_est (D050).
func TestValidateCEst(t *testing.T) {
	base := Plan{Out: "o", Probe: "p", ServeBin: "s", LoadBin: "l", Server: 1, LoadN: 1, Image: "i"}
	c := func(name string, mod func(*Config)) Config {
		cfg := Config{Name: name, Addr: "a", Groups: []string{"g"}, Files: []string{"f"}, SLOMS: 10}
		mod(&cfg)
		return cfg
	}
	sel := func(c *Config) { c.Selection = "sel.json" }
	for name, tc := range map[string]struct {
		cfgs []Config
		want string // "" for a valid plan
	}{
		"selection":            {[]Config{c("A", sel)}, ""},
		"plan's times":         {[]Config{c("A", func(c *Config) { c.MeanMS, c.P99MS = 1, 2 })}, ""},
		"comparator after":     {[]Config{c("A", sel), c("Q", func(c *Config) { c.CEstFrom = "A" })}, ""},
		"none":                 {[]Config{c("A", func(*Config) {})}, "needs a selection file"},
		"selection and times":  {[]Config{c("A", func(c *Config) { sel(c); c.MeanMS = 1 })}, "comes from the selection"},
		"comparator first":     {[]Config{c("Q", func(c *Config) { c.CEstFrom = "A" }), c("A", sel)}, "not a configuration of this system before it"},
		"comparator of itself": {[]Config{c("Q", func(c *Config) { c.CEstFrom = "Q" })}, "not a configuration"},
		"chain":                {[]Config{c("A", sel), c("Q", func(c *Config) { c.CEstFrom = "A" }), c("R", func(c *Config) { c.CEstFrom = "Q" })}, "not a configuration of this system"},
		"comparator with time": {[]Config{c("A", sel), c("Q", func(c *Config) { c.CEstFrom = "A"; c.P99MS = 3 })}, "time in process too"},
	} {
		plan := base
		plan.Configs = tc.cfgs
		err := validate(plan)
		if (tc.want == "") != (err == nil) || (err != nil && !strings.Contains(err.Error(), tc.want)) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
		}
	}
}

// TestInProcess reads the mean and p99 from cmd/selection's output, and
// refuses one without them.
func TestInProcess(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "sel.json")
	write := func(s string) {
		if err := os.WriteFile(path, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	c := Config{Selection: path}
	write(`{"selected": {"config": "float32-float32-ef40"}, "mean_ns": 1500000, "p99_ns": 4200000}`)
	if mean, p99, err := c.inProcess(); err != nil || mean != 1.5 || p99 != 4.2 {
		t.Fatalf("mean %v, p99 %v (%v)", mean, p99, err)
	}
	for _, bad := range []string{`{"none": true}`, `{"selected": {"config": "x"}, "mean_ns": 1500000}`} {
		write(bad)
		if _, _, err := c.inProcess(); err == nil {
			t.Errorf("%s: no error", bad)
		}
	}
}
