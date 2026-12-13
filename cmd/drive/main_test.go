package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/serve"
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
	selPath := filepath.Join(t.TempDir(), "sel.json")
	if err := os.WriteFile(selPath, []byte(`{"model": "m", "tier": "dense", "selected": {"config": "float32-int8-ef64"}, "mean_ns": 1000000, "p99_ns": 2000000}`), 0o644); err != nil {
		t.Fatal(err)
	}
	// Another configuration's selection file: the hybrid tier's.
	otherSel := filepath.Join(t.TempDir(), "other.json")
	if err := os.WriteFile(otherSel, []byte(`{"model": "m", "tier": "hybrid", "selected": {"config": "float32-float32-ef40-d100-b1000"}, "mean_ns": 3000000, "p99_ns": 5000000}`), 0o644); err != nil {
		t.Fatal(err)
	}
	c := func(name string, mod func(*Config)) Config {
		cfg := Config{Name: name, Addr: "a", Groups: []string{"g"}, Files: []string{"f"}, SLOMS: 10,
			Serve: []string{"-model", "m", "-code=int8", "-ef", "64", "-no-encoder"}, Load: []string{"-mode", "dense", "-queries", "v"}}
		mod(&cfg)
		return cfg
	}
	sel := func(c *Config) { c.Selection = selPath }
	for name, tc := range map[string]struct {
		cfgs []Config
		want string // "" for a valid plan
	}{
		"selection":            {[]Config{c("A", sel)}, ""},
		"plan's times":         {[]Config{c("A", func(c *Config) { c.MeanMS, c.P99MS = 1, 2 })}, ""},
		"comparator after":     {[]Config{c("A", sel), c("Q", func(c *Config) { c.CEstFrom = "A" })}, ""},
		"none":                 {[]Config{c("A", func(*Config) {})}, "needs a selection file"},
		"selection and times":  {[]Config{c("A", func(c *Config) { sel(c); c.MeanMS = 1 })}, "more than one of"},
		"comparator first":     {[]Config{c("Q", func(c *Config) { c.CEstFrom = "A" }), c("A", sel)}, "not a configuration of this system before it"},
		"comparator of itself": {[]Config{c("Q", func(c *Config) { c.CEstFrom = "Q" })}, "not a configuration"},
		"chain":                {[]Config{c("A", sel), c("Q", func(c *Config) { c.CEstFrom = "A" }), c("R", func(c *Config) { c.CEstFrom = "Q" })}, "not a configuration of this system"},
		"comparator with time": {[]Config{c("A", sel), c("Q", func(c *Config) { c.CEstFrom = "A"; c.P99MS = 3 })}, "time in process too"},
		"no selection file":    {[]Config{c("A", func(c *Config) { c.Selection = selPath + ".missing" })}, "no such file"},
		"another's selection":  {[]Config{c("A", func(c *Config) { c.Selection = otherSel })}, "selects m hybrid float32-float32-ef40-d100-b1000, and configuration A serves m dense float32-int8-ef64"},
		"another ef":           {[]Config{c("A", func(c *Config) { sel(c); c.Serve = []string{"-model", "m", "-code", "int8", "-ef", "65"} })}, "serves m dense float32-int8-ef65"},
		"another model":        {[]Config{c("A", func(c *Config) { sel(c); c.Serve[1] = "n" })}, "serves n dense"},
		"another tier":         {[]Config{c("A", func(c *Config) { sel(c); c.Load = []string{"-queries", "v"} })}, "serves m hybrid float32-int8-ef64-d100-b1000"},
		"times not written":    {[]Config{c("A", func(c *Config) { c.Times = selPath + ".jsonl" })}, "neither written by a timing"},
	} {
		plan := base
		plan.Configs = tc.cfgs
		err := validate(plan)
		if (tc.want == "") != (err == nil) || (err != nil && !strings.Contains(err.Error(), tc.want)) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
		}
	}
	// A times file that a timing of the plan writes passes before it exists.
	plan := base
	plan.Configs = []Config{c("A", func(c *Config) { c.Times = "/out/fiqa.jsonl" })}
	plan.Timings = []Timing{{Name: "fiqa", Serve: []string{"-times", "/out/fiqa.jsonl"}}}
	if err := validate(plan); err != nil {
		t.Errorf("times written by a timing: %v", err)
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
	c := Config{Selection: path, Serve: []string{"-model", "m", "-ef", "40"}, Load: []string{"-mode", "dense", "-queries", "v"}}
	write(`{"model": "m", "tier": "dense", "selected": {"config": "float32-float32-ef40"}, "mean_ns": 1500000, "p99_ns": 4200000}`)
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

func TestValidateHeadroomAndR0(t *testing.T) {
	cfg := func(name string) Config {
		return Config{Name: name, Addr: "a", Groups: []string{"g"}, Files: []string{"f"}, SLOMS: 10, MeanMS: 1, P99MS: 2}
	}
	base := func() Plan {
		return Plan{Out: "o", Probe: "p", ServeBin: "s", LoadBin: "l", Server: 8, LoadN: 8, Image: "i", Configs: []Config{cfg("A")},
			Headroom: &Headroom{StubBin: "stub", Addr: "x", Load: []string{"-mode", "dense"}, LoadCPUs: []int{8, 4}}}
	}
	if err := validate(base()); err != nil {
		t.Fatal(err)
	}
	r0 := base()
	r0.R0 = &R0{Config: "A"}
	if err := validate(r0); err != nil {
		t.Fatal(err)
	}
	for name, tc := range map[string]struct {
		mod  func(*Plan)
		want string
	}{
		"ceiling too":     {func(p *Plan) { p.Ceiling = 5000 }, "names one too"},
		"no load cpus":    {func(p *Plan) { p.Headroom.LoadCPUs = []int{4} }, "must hold load_cpus 8"},
		"too many":        {func(p *Plan) { p.Headroom.LoadCPUs = []int{8, 16} }, "none above it"},
		"no stub":         {func(p *Plan) { p.Headroom.StubBin = "" }, "stub_bin"},
		"cpus twice":      {func(p *Plan) { p.Headroom.LoadCPUs = []int{8, 4, 8} }, "twice"},
		"rate twice":      {func(p *Plan) { p.Headroom.Rates = []float64{1000, 1000} }, "twice"},
		"R0 one size":     {func(p *Plan) { p.R0 = &R0{Config: "A"}; p.Headroom.LoadCPUs = []int{8} }, "second, smaller"},
		"R0 no headroom":  {func(p *Plan) { p.R0 = &R0{Config: "A"}; p.Headroom = nil }, "second, smaller"},
		"R0 two configs":  {func(p *Plan) { p.R0 = &R0{Config: "A"}; p.Configs = append(p.Configs, cfg("B")) }, "alone"},
		"R0 other config": {func(p *Plan) { p.R0 = &R0{Config: "B"} }, "alone"},
	} {
		p := base()
		tc.mod(&p)
		if err := validate(p); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
		}
	}
}

// TestTimesOf: over all queries of the file, the medians of the kept
// passes' means and p99s, the warm-up left out.
func TestTimesOf(t *testing.T) {
	path := filepath.Join(t.TempDir(), "t.jsonl")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	enc := json.NewEncoder(f)
	// Two queries; per pass (x, y) in µs: warm-up (900, 900), then (1, 3),
	// (2, 4), (10, 30), (3, 5): means 2, 3, 20, 4 → 3.5; p99s 3, 4, 30, 5
	// → 4.5.
	for p, v := range [][2]int64{{900, 900}, {1, 3}, {2, 4}, {10, 30}, {3, 5}} {
		for i, q := range []string{"x", "y"} {
			if err := enc.Encode(serve.TimeRecord{Config: "c", Seed: 1, Pass: p, Query: q, Total: v[i] * 1000}); err != nil {
				t.Fatal(err)
			}
		}
	}
	f.Close() //nolint:errcheck // written
	if mean, p99, err := timesOf(path); err != nil || mean != 0.0035 || p99 != 0.0045 {
		t.Fatalf("mean %v ms, p99 %v ms (%v), want 0.0035 and 0.0045", mean, p99, err)
	}
}

func TestValidateBlocks(t *testing.T) {
	cfg := Config{Name: "A", Addr: "a", Groups: []string{"g"}, Files: []string{"f"}, SLOMS: 10, MeanMS: 1, P99MS: 2}
	plan := func(bl Blocks, cfgs ...Config) Plan {
		return Plan{Out: "o", Probe: "p", ServeBin: "s", LoadBin: "l", Server: 8, LoadN: 8, Image: "i", Configs: cfgs, Blocks: &bl}
	}
	entry := Timing{Name: "lucene", Bin: "java", Serve: []string{"-times", "{dir}/t.jsonl"}}
	for name, tc := range map[string]struct {
		plan Plan
		want string // "" for a valid plan
	}{
		"served first":      {plan(Blocks{Kind: served, Seed: 1, Numbers: []int{1, 2, 3, 4}, First: true}, cfg), ""},
		"served later":      {plan(Blocks{Kind: served, Seed: 1, Numbers: []int{5, 6, 7}, Common: map[string][2]float64{"g": {1, 2}}}, cfg), ""},
		"in process":        {plan(Blocks{Kind: inProcess, Seed: 1, Numbers: []int{1}, InProcess: []Timing{entry}}), ""},
		"later, no rates":   {plan(Blocks{Kind: served, Seed: 1, Numbers: []int{5}}, cfg), "every group"},
		"both kinds":        {plan(Blocks{Kind: served, Seed: 1, Numbers: []int{1}, First: true, InProcess: []Timing{entry}}, cfg), "no in_process"},
		"in process, cfgs":  {plan(Blocks{Kind: inProcess, Seed: 1, Numbers: []int{1}, InProcess: []Timing{entry}}, cfg), "no configurations"},
		"no numbers":        {plan(Blocks{Kind: served, Seed: 1, First: true}, cfg), "numbers"},
		"number twice":      {plan(Blocks{Kind: served, Seed: 1, Numbers: []int{1, 1}, First: true}, cfg), "once"},
		"kind":              {plan(Blocks{Kind: "both", Seed: 1, Numbers: []int{1}}, cfg), "block kind"},
		"entry twice":       {plan(Blocks{Kind: inProcess, Seed: 1, Numbers: []int{1}, InProcess: []Timing{entry, entry}}), "of its own"},
		"in process, first": {plan(Blocks{Kind: inProcess, Seed: 1, Numbers: []int{1}, First: true, InProcess: []Timing{entry}}), "no configurations, first"},
	} {
		err := validate(tc.plan)
		if (tc.want == "") != (err == nil) || (err != nil && !strings.Contains(err.Error(), tc.want)) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
		}
	}
	p := plan(Blocks{Kind: served, Seed: 1, Numbers: []int{1}, First: true}, cfg)
	p.R0 = &R0{Config: "A"}
	p.Headroom = &Headroom{StubBin: "s", Addr: "a", Load: []string{"x"}, LoadCPUs: []int{8, 4}}
	if err := validate(p); err == nil || !strings.Contains(err.Error(), "not both") {
		t.Errorf("R0 and blocks: %v", err)
	}
}

func TestServed(t *testing.T) {
	for _, tc := range []struct {
		serve, load []string
		want        string
	}{
		{[]string{"-model", "m"}, nil, "m e2e float32-float32-ef100-d100-b1000"},
		{[]string{"--model=m", "-encoder", "int8", "-ef=30", "-dense-depth", "50", "-bm25-depth", "200", "-code", "binary"}, []string{"-mode", "hybrid"}, "m e2e int8-binary-ef30-d50-b200"},
		{[]string{"-model", "m", "-no-encoder", "-ef", "30"}, []string{"-queries", "v"}, "m hybrid float32-float32-ef30-d100-b1000"},
		{[]string{"-model", "m", "-ef", "30", "-ef", "40"}, []string{"-mode=dense", "-queries=v"}, "m dense float32-float32-ef40"},
	} {
		c := Config{Name: "A", Serve: tc.serve, Load: tc.load}
		if got, err := c.served(); err != nil || got != tc.want {
			t.Errorf("%v %v: %q, %v; want %q", tc.serve, tc.load, got, err, tc.want)
		}
	}
	for _, load := range [][]string{{"-mode", "dense"}, {"-mode", "bm25", "-queries", "v"}, {"-mode", "dense", "-queries="}} {
		c := Config{Name: "A", Serve: []string{"-model", "m"}, Load: load}
		if _, err := c.served(); err == nil {
			t.Errorf("%v: no error", load)
		}
	}
	if _, err := (&Config{Name: "A", Serve: []string{"-model", "m", "-seed", "2"}}).served(); err == nil {
		t.Error("graph 2: no error")
	}
}
