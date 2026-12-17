package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/driver"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
)

func writeJSONFile(t *testing.T, path string, v any) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func f64(v float64) *float64 { return &v }

// testRun writes a measured run dir/name whose attempts gave the probe
// records runs; counted is the attempt that counts, 0 for none.
func testRun(t *testing.T, dir, name string, counted int, flagged bool, requests int, runs ...driver.Run) {
	t.Helper()
	writeJSONFile(t, filepath.Join(dir, name+".json"), driver.Measured{Attempts: len(runs), Counted: counted, Flagged: flagged})
	for i, r := range runs {
		sub := filepath.Join(dir, fmt.Sprintf("%s-%d", name, i+1))
		writeJSONFile(t, filepath.Join(sub, "probe.json"), r)
		sum := map[string]any{"requests": requests, "anon_kb": 1024 * (100 + i), "file_kb": 1024 * 20}
		if requests >= 10000 {
			sum["p999_ms"] = 9.5 + float64(i)
		}
		writeJSONFile(t, filepath.Join(sub, "load", "summary.json"), sum)
	}
}

func machine(t *testing.T, dir, pod, boot string) {
	t.Helper()
	cpus := make([]int, 32)
	sib := map[int]string{}
	for i := range cpus {
		cpus[i] = i
		sib[i] = fmt.Sprintf("%d,%d", i-i%2, i-i%2+1)
	}
	writeJSONFile(t, filepath.Join(dir, "machine.json"), map[string]any{
		"machine":    map[string]any{"cpu_model": "Test CPU", "cpus": cpus, "thread_siblings": sib, "kernel": "6.8.0", "mem_total_kb": 128 << 20, "host": map[string]string{"boot_id": boot, "hostname": "container-" + pod}},
		"assignment": map[string]any{"server": []int{0, 1, 2, 3, 4, 5, 6, 7}, "load": []int{8, 9, 10, 11, 12, 13, 14, 15}, "probe": 16},
		"pod":        map[string]string{"RUNPOD_POD_ID": pod},
	})
}

const (
	denseBGE = bgeBase + " dense float32-float32-ef64"
	e2eBGE   = bgeBase + " e2e int8-float32-ef40-d100-b1000"
	e2eMx    = "mixedbread-ai/mxbai-embed-large-v1 e2e float32-int8-ef30-d50-b200"
)

func servingFixture(t *testing.T) (servingFiles, string) {
	root := t.TempDir()
	r1 := filepath.Join(root, "r1")
	machine(t, r1, "pod1", "boot-a")
	writeJSONFile(t, filepath.Join(r1, "reference.json"), map[string]any{"reference_unsteady": true})
	out := func(name, served string, capacity float64, mod func(*roundOutcome)) roundOutcome {
		o := roundOutcome{Outcome: driver.Outcome{Name: name, Served: served, CommonGroup: "g", Capacity: capacity}, Common: [2]float64{400, 600}, Resident: 1000, PageBytes: 4096}
		mod(&o)
		return o
	}
	writeJSONFile(t, filepath.Join(r1, "round.json"), map[string]any{"round": "R1", "outcomes": []roundOutcome{
		out("A", denseBGE, 800, func(o *roundOutcome) { o.CommonFlagged[1] = true; o.MissedBelow = 160 }),
		out("B", e2eBGE, 0, func(o *roundOutcome) { o.Reason = driver.CalibrationNoCEst }),
		out("C", e2eMx, 1600, func(o *roundOutcome) { o.Flagged = true }),
	}})
	// A at its lower common rate: three runs, the second counted on its
	// second attempt; one window holds fewer than 10,000 requests.
	for i, p := range []float64{2, 4, 3} {
		d := filepath.Join(r1, "A", "common-g-1")
		r := driver.Run{Rate: 400, P50ms: f64(p / 2), P99ms: f64(p)}
		if i == 1 {
			testRun(t, d, fmt.Sprintf("rep-%d", i+1), 2, false, 9000, driver.Run{Rate: 400, Invalid: []string{"lag"}}, r)
		} else {
			testRun(t, d, fmt.Sprintf("rep-%d", i+1), 1, false, 20000, r)
		}
		testRun(t, filepath.Join(r1, "A", "common-g-2"), fmt.Sprintf("rep-%d", i+1), 1, i == 0, 20000, driver.Run{Rate: 600, P50ms: f64(p), P99ms: f64(2 * p)})
		// Another group's runs, which A's record does not give.
		testRun(t, filepath.Join(r1, "A", "common-h-1"), fmt.Sprintf("rep-%d", i+1), 1, false, 20000, driver.Run{Rate: 1, P50ms: f64(100), P99ms: f64(100)})
	}
	for i, p := range []float64{5, 6, 7} {
		testRun(t, filepath.Join(r1, "C", "common-g-1"), fmt.Sprintf("rep-%d", i+1), 1, false, 20000, driver.Run{Rate: 400, P50ms: f64(1), P99ms: f64(p)})
		testRun(t, filepath.Join(r1, "B", "common-g-1"), fmt.Sprintf("rep-%d", i+1), 1, false, 20000, driver.Run{Rate: 400, P50ms: f64(1), P99ms: f64(p + 10)})
	}
	// C's third run at 400/s has an infinite p99.9, which cmd/load leaves
	// out of a window of 20,000 requests.
	writeJSONFile(t, filepath.Join(r1, "C", "common-g-1", "rep-3-1", "load", "summary.json"), map[string]any{"requests": 20000, "anon_kb": 1024 * 100, "file_kb": 1024 * 20})
	// The working-set runs, which run once: A's flagged; B's flagged and
	// naming page faults, which that run is exempt from; C's neither.
	writeJSONFile(t, filepath.Join(r1, "A", "working-set", "probe.json"), driver.Run{Rate: 400, Invalid: []string{}, Flags: []string{"memory latency"}})
	writeJSONFile(t, filepath.Join(r1, "B", "working-set", "probe.json"), driver.Run{Rate: 400, Invalid: []string{"12 major page faults of the server in the window"}, Flags: []string{"cpu"}})
	writeJSONFile(t, filepath.Join(r1, "C", "working-set", "probe.json"), driver.Run{Rate: 400, Invalid: []string{"12 major page faults of the server in the window"}, Flags: []string{}})
	// A capacity run invalid three times.
	testRun(t, filepath.Join(r1, "A", "capacity"), "rate-3", 0, false, 20000,
		driver.Run{Rate: 960, Invalid: []string{"lag p99 1.2 ms"}}, driver.Run{Rate: 960, Invalid: []string{"lag p99 1.2 ms", "sent 98%"}}, driver.Run{Rate: 960, Invalid: []string{"sent 98%"}})

	// R2: blocks of B and C over three pods, 4, 3 and 3; R2c's block 10 is
	// void and left out, and B has no capacity in one block.
	capC := []float64{1600, 1680, 1520, 1600, 1760, 1600, 1440, 1600, 1680, 1600}
	pods := []struct {
		name    string
		numbers []int
	}{{"R2a", []int{1, 2, 3, 4}}, {"R2b", []int{5, 6, 7}}, {"R2c", []int{8, 9, 10, 11}}, {"R2d", []int{12}}}
	var rounds []roundDir
	rounds = append(rounds, roundDir{"R1", r1})
	for _, p := range pods {
		dir := filepath.Join(root, p.name)
		machine(t, dir, p.name, "boot-"+p.name)
		if p.name == "R2d" {
			// Another CPU model than R1's: left out of the headline table.
			var m map[string]any
			b, err := os.ReadFile(filepath.Join(dir, "machine.json"))
			if err != nil || json.Unmarshal(b, &m) != nil {
				t.Fatal(err)
			}
			m["machine"].(map[string]any)["cpu_model"] = "Other CPU"
			writeJSONFile(t, filepath.Join(dir, "machine.json"), m)
		}
		var blocks []map[string]any
		for _, n := range p.numbers {
			held := n != 10
			i := n - 1
			if n >= 11 {
				i = 9
			}
			c := driver.BlockOutcome{Outcome: driver.Outcome{Name: "C", Served: e2eMx, CommonGroup: "g", Capacity: capC[i]},
				// Another group's lower rate first: the p99 is taken at R1's
				// lower rate, 400/s, whichever group runs it.
				Common: []driver.CommonRun{{Group: "q", Index: 1, Rate: 300, Valid: true, P99ms: f64(2)},
					{Group: "g", Index: 1, Rate: 400, Valid: true, P99ms: f64(6 + float64(i%3))}, {Group: "g", Index: 2, Rate: 600, Valid: true, P99ms: f64(50)}}}
			b := driver.BlockOutcome{Outcome: driver.Outcome{Name: "B", Served: e2eBGE, CommonGroup: "g", Capacity: 800},
				Common: []driver.CommonRun{{Group: "g", Index: 1, Rate: 400, Valid: true, P99ms: f64(16)}}}
			if n == 2 {
				b.Capacity, b.Reason = 0, driver.CalibrationNoCEst
			}
			blocks = append(blocks, map[string]any{"number": n, "held": held, "outcomes": []driver.BlockOutcome{c, b}})
		}
		writeJSONFile(t, filepath.Join(dir, "blocks.json"), map[string]any{"kind": "served", "blocks": blocks})
		// A throttled run voided a try: one attempt, not invalid three times.
		writeJSONFile(t, filepath.Join(dir, "block-3", "try-1", "C", "common-g-1", "run.json"), driver.Measured{Attempts: 1, Void: true})
		writeJSONFile(t, filepath.Join(dir, "block-3", "try-1", "C", "common-g-1", "run-1", "probe.json"), driver.Run{Rate: 400, Invalid: []string{"throttled"}})
		rounds = append(rounds, roundDir{p.name, dir})
	}

	sel := filepath.Join(root, "sel")
	writeJSONFile(t, filepath.Join(sel, "dense-f32.json"), map[string]any{"model": bgeBase, "tier": "dense", "code": "float32", "selected": map[string]any{"config": "float32-float32-ef64"},
		"mean_ns": 1234567, "b": map[string]any{"loss": 0.0012, "low": -0.0003, "high": 0.003, "build1": 0.0011}, "exact_ndcg10": 0.5})
	writeJSONFile(t, filepath.Join(sel, "dense-bin.json"), map[string]any{"model": bgeBase, "tier": "dense", "code": "binary", "none": true, "exact_ndcg10": 0.5})
	writeJSONFile(t, filepath.Join(sel, "e2e-arctic.json"), map[string]any{"model": "Snowflake/snowflake-arctic-embed-m-v1.5", "tier": "e2e", "none": true, "exact_ndcg10": 0.52})
	stage := func(m int64) map[string]int64 {
		return map[string]int64{"median_ns": m, "min_ns": m - 1000, "max_ns": m + 2000}
	}
	writeJSONFile(t, filepath.Join(sel, "e2e-bge.json"), map[string]any{"model": bgeBase, "tier": "e2e", "selected": map[string]any{"config": "int8-float32-ef40-d100-b1000"},
		"stages": map[string]any{"encode": stage(20e6), "bm25": stage(3e6), "hnsw": stage(1e6), "fusion": stage(5000), "total": stage(24e6)},
		"b":      map[string]any{"loss": 0.002, "low": 0.001, "high": 0.004, "build1": 0.002, "above_delta": true}, "exact_ndcg10": 0.55})
	writeJSONFile(t, filepath.Join(sel, "e2e-mx.json"), map[string]any{"model": "mixedbread-ai/mxbai-embed-large-v1", "tier": "e2e", "selected": map[string]any{"config": "float32-int8-ef30-d50-b200"},
		"b": map[string]any{"loss": 0, "low": 0, "high": 0, "build1": 0}, "exact_ndcg10": 0.6})
	price := filepath.Join(root, "price.json")
	writeJSONFile(t, price, map[string]any{"read_at": "2026-12-20T10:00:00Z", "types": map[string]any{
		"cpu3g": map[string]any{"usd_per_vcpu_hour": 0.04, "memory_gb_per_vcpu": 4},
		"cpu3c": map[string]any{"usd_per_vcpu_hour": 0.03, "memory_gb_per_vcpu": 2},
		"cpu3m": map[string]any{"usd_per_vcpu_hour": 0.05, "memory_gb_per_vcpu": 8}}})
	builds := filepath.Join(root, "builds")
	writeJSONFile(t, filepath.Join(builds, "bge-1.json"), map[string]any{"model": bgeBase, "graphs": []map[string]any{{"seed": 1, "seconds": 361.4}}})
	writeJSONFile(t, filepath.Join(builds, "bge-2.json"), map[string]any{"model": bgeBase, "graphs": []map[string]any{{"seed": 2, "seconds": 400}}})
	doc := filepath.Join(root, "doc.md")
	var d strings.Builder
	for _, name := range []string{"serving-environment", "serving-stages", "serving-dense", "serving-e2e", "serving-headline", "serving-invalid"} {
		fmt.Fprintf(&d, "<!-- %s -->\nold\n<!-- /%s -->\n", name, name)
	}
	if err := os.WriteFile(doc, []byte(d.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return servingFiles{rounds: rounds, sel: sel, price: price, builds: builds}, doc
}

func section(t *testing.T, text, name string) string {
	t.Helper()
	i := strings.Index(text, "<!-- "+name+" -->\n")
	j := strings.Index(text, "<!-- /"+name+" -->")
	if i < 0 || j < i {
		t.Fatalf("no section %s", name)
	}
	return text[i+len("<!-- "+name+" -->\n") : j]
}

func row(t *testing.T, sec, prefix string) []string {
	t.Helper()
	for _, l := range strings.Split(sec, "\n") {
		if strings.HasPrefix(l, prefix) {
			f := strings.Split(strings.Trim(l, "|"), " | ")
			for i := range f {
				f[i] = strings.TrimSpace(f[i])
			}
			return f
		}
	}
	t.Fatalf("no row %q in\n%s", prefix, sec)
	return nil
}

func TestServingTables(t *testing.T) {
	sf, doc := servingFixture(t)
	b, err := os.ReadFile(doc)
	if err != nil {
		t.Fatal(err)
	}
	text, err := servingTables(string(b), sf)
	if err != nil {
		t.Fatal(err)
	}
	check := func(table string, got []string, want ...string) {
		t.Helper()
		if strings.Join(got, " | ") != strings.Join(want, " | ") {
			t.Errorf("%s:\n got %q\nwant %q", table, got, want)
		}
	}

	env := section(t, text, "serving-environment")
	check("environment", row(t, env, "| R1 "), "R1", "pod1", "Test CPU", "32", "16", "6.8.0", "128.0 GiB", "0.0400 USD (cpu3g), 2026-12-20T10:00:00Z")
	if strings.Count(env, "reference runs were still not steady") != 1 || !strings.Contains(env, "\nR1's reference runs were still not steady in their third set; its references are that set's medians.\n") {
		t.Errorf("environment: R1's reference runs not marked once\n%s", env)
	}
	if strings.Contains(env, "different hosts") {
		t.Errorf("environment: every pair has a different boot ID, yet\n%s", env)
	}

	check("stages", row(t, section(t, text, "serving-stages"), "| "+bgeBase), bgeBase, "0.5500", "int8-float32-ef40-d100-b1000",
		"20.000 [19.999, 20.002]", "3.000 [2.999, 3.002]", "1.000 [0.999, 1.002]", "0.005 [0.004, 0.007]", "24.000 [23.999, 24.002]")

	dense := section(t, text, "serving-dense")
	// p50 and p99 at 400/s: medians of 1, 2, 1.5 and 2, 4, 3; at 600/s
	// one run counts flagged and round.json marks the rate flagged.
	check("dense", row(t, dense, "| "+bgeBase+" | 0.5000 | float32"), bgeBase, "0.5000", "float32", "64", "0.0012 [-0.0003, 0.0030]", "0.0011", "1.235", "100.0 (missed its SLO at 20.0)",
		"400/s: 1.50 [1.00, 2.00] / 3.00 [2.00, 4.00]; 600/s: 3.00 [2.00, 4.00] / 6.00 [4.00, 8.00] *", "120 [120, 121] MiB", "4 MiB *", "361")
	check("dense binary", row(t, dense, "| "+bgeBase+" | 0.5000 | binary"), bgeBase, "0.5000", "binary", "no configuration within δ on A", "–", "–", "–", "–", "–", "–", "–", "361")

	e2e := section(t, text, "serving-e2e")
	// No capacity: the reason; the common rates still run.
	check("e2e BGE", row(t, e2e, "| "+bgeBase), bgeBase, "0.5500", "int8", "int8-float32-ef40-d100-b1000", "0.0020 [0.0010, 0.0040] above δ",
		"no capacity: "+driver.CalibrationNoCEst, "400/s: 1.00 [1.00, 1.00] / 16.00 [15.00, 17.00] / 9.50 [9.50, 9.50]; 600/s: invalid", "120 [120, 120] MiB", "4 MiB *", "–")
	// A flagged capacity is marked; 10^6 × 0.04 / (3,600 × 200) and the
	// cheapest type holding 4 MiB, cpu3c.
	check("e2e mxbai", row(t, e2e, "| mixedbread"), "mixedbread-ai/mxbai-embed-large-v1", "0.6000", "float32", "float32-int8-ef30-d50-b200", "0.0000 [0.0000, 0.0000]",
		"200.0 *", "400/s: 1.00 [1.00, 1.00] / 6.00 [5.00, 7.00] / 9.50 [9.50, ∞]; 600/s: invalid", "120 [120, 120] MiB", "4 MiB", "0.0556 (cpu3g); 0.0417 (cpu3c) *")

	head := section(t, text, "serving-headline")
	// C: R1's capacity is flagged, so no difference of throughput; ten held
	// blocks (R2c's block 10 void), resolved for p99 against R1's 6.
	var p99s []float64
	for i := range 10 {
		p99s = append(p99s, 6+float64(i%3))
	}
	ones := make([]float64, 10)
	for i := range ones {
		ones[i] = 6
	}
	cmp, err := selection.CompareBlocks(p99s, ones)
	if err != nil {
		t.Fatal(err)
	}
	// Per-vCPU block figures 200, 210, 190, 200 | 220, 200, 180 | 200, 210,
	// (void), 200: median 200, pods' medians 200, 200, 200.
	check("headline C", row(t, head, "| "+e2eMx), e2eMx, "200.0 *; 6.00 [5.00, 7.00] ms", "200.0 [pods 200.0 to 200.0], 10 blocks; 7.00 ms [pods 6.50 to 7.00], 10 blocks",
		fmt.Sprintf("R1 flagged; %.2f [%.2f, %.2f]", cmp.Mean, cmp.Low, cmp.High))
	// B: no capacity in R1, and none in one block of R2; ten held blocks
	// give its p99, so the difference is resolved: 16 − 16 = 0.
	check("headline B", row(t, head, "| "+e2eBGE), e2eBGE, "no capacity: "+driver.CalibrationNoCEst+"; 16.00 [15.00, 17.00] ms",
		"100.0 [pods 100.0 to 100.0], 9 blocks, 1 without; 16.00 ms [pods 16.00 to 16.00], 10 blocks", "R1 has no capacity; 0.00 [0.00, 0.00]")
	if !strings.Contains(head, "R2d ran on Other CPU, not R1's Test CPU: its blocks are left out of this table.") {
		t.Errorf("headline: no note of R2d's CPU model\n%s", head)
	}
	check("headline A", row(t, head, "| "+denseBGE), denseBGE, "100.0 (missed its SLO at 20.0); 3.00 [2.00, 4.00] ms", "–; –", "–; –")

	// No end-to-end configuration within δ: the table says so.
	check("e2e arctic", row(t, e2e, "| Snowflake"), "Snowflake/snowflake-arctic-embed-m-v1.5", "0.5200", "–", "no configuration within δ on A", "–", "–", "–", "–", "–", "–")

	inv := section(t, text, "serving-invalid")
	check("invalid", row(t, inv, "| R1"), "R1", "A", "960/s", "lag p99 1.2 ms; sent 98%")
	if strings.Count(inv, "\n") != 3 {
		t.Errorf("invalid runs: want one row\n%s", inv)
	}
}

func TestServingTablesMatchTheDocument(t *testing.T) {
	doc, err := os.ReadFile("../../docs/BENCHMARKS.md")
	if err != nil {
		t.Fatal(err)
	}
	r1 := "../../results/s4/R1/results"
	got, err := servingTables(string(doc), servingFiles{
		rounds: []roundDir{{"R1", r1 + "/drive/r1"}},
		sel:    r1 + "/sel",
		price:  r1 + "/price.json",
		builds: r1 + "/build",
	})
	if err != nil {
		t.Fatal(err)
	}
	if got != string(doc) {
		t.Fatal("the serving tables in docs/BENCHMARKS.md differ from those of results/s4/R1; run make serving-table")
	}
}

// TestHeadlineNotResolved: below 10 held blocks the difference reads not
// resolved.
func TestHeadlineNotResolved(t *testing.T) {
	s := series{values: []float64{1, 2, 3}}
	if got, err := diffCell(s, 1, "", "%.1f"); err != nil || got != "not resolved (3 blocks)" {
		t.Fatalf("%q, %v", got, err)
	}
}

// TestSameHost: pods whose every identifier read is equal are said not to
// be shown on different hosts.
func TestSameHost(t *testing.T) {
	root := t.TempDir()
	machine(t, filepath.Join(root, "a"), "a", "boot")
	// R0's reference.json, before D062: not steady, and no mark.
	writeJSONFile(t, filepath.Join(root, "a", "reference.json"), map[string]any{"steady": false, "cpu_ns": []int{246, 216, 210}})
	machine(t, filepath.Join(root, "b"), "b", "boot")
	var rs []*round
	for _, n := range []string{"a", "b"} {
		r, err := readRound(roundDir{n, filepath.Join(root, n)})
		if err != nil {
			t.Fatal(err)
		}
		rs = append(rs, r)
	}
	if got := environmentTable(rs, nil); !strings.Contains(got, "No identifier of the host shows that a and b ran on different hosts.") || strings.Contains(got, "not steady") {
		t.Fatalf("%s", got)
	}
}

// TestBlockTwice: a block held in two rounds' files is an error, not two
// blocks.
func TestBlockTwice(t *testing.T) {
	sf, doc := servingFixture(t)
	sf.rounds = append(sf.rounds, roundDir{"R2a-again", sf.rounds[1].dir})
	b, err := os.ReadFile(doc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := servingTables(string(b), sf); err == nil || !strings.Contains(err.Error(), "held in both R2a and R2a-again") {
		t.Fatalf("%v", err)
	}
}

// TestMissedAtCalibration: a calibration run that missed the SLO below the
// capacity is the rate beside it when no higher rate below it missed (D062).
func TestMissedAtCalibration(t *testing.T) {
	o := driver.Outcome{Capacity: 800, Calibration: &driver.Calibration{Rate: 40}}
	for _, c := range []struct {
		missed float64
		meets  bool
		want   string
	}{
		{0, false, "100.0 (missed its SLO at 5.0)"},
		{160, false, "100.0 (missed its SLO at 20.0)"},
		{0, true, "100.0"},
	} {
		o.MissedBelow, o.Calibration.Meets = c.missed, c.meets
		if got := perVCPU(o, 8); got != c.want {
			t.Errorf("missed at %v, calibration meets %v: got %q, want %q", c.missed, c.meets, got, c.want)
		}
	}
}
