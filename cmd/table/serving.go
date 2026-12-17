package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/driver"
	"github.com/sHyanorn/retrieval-lab/internal/probe"
	"github.com/sHyanorn/retrieval-lab/internal/selection"
)

// bgeBase is the model whose float32 dense configuration is a headline
// configuration, beside each model's end-to-end one (D046).
const bgeBase = "BAAI/bge-base-en-v1.5"

// servingFiles are the inputs of -serving.
type servingFiles struct {
	rounds []roundDir // in the order given
	sel    string     // directory of cmd/selection's outputs, *.json
	price  string     // price file
	builds string     // directory of cmd/build's outputs, *.json
}

type roundDir struct{ name, dir string }

// priceFile is -price: Runpod's prices per vCPU-hour of the CPU types and
// their memory per vCPU, read at one time.
type priceFile struct {
	ReadAt string `json:"read_at"`
	Types  map[string]struct {
		USD float64 `json:"usd_per_vcpu_hour"`
		GB  float64 `json:"memory_gb_per_vcpu"`
	} `json:"types"`
}

// costTypes are the CPU types of BENCHMARKS' Cost, cpu3g first.
var costTypes = []string{"cpu3g", "cpu3c", "cpu3m"}

// machineFile is what the table reads of cmd/drive's machine.json.
type machineFile struct {
	Machine    probe.Machine     `json:"machine"`
	Assignment probe.Assignment  `json:"assignment"`
	Pod        map[string]string `json:"pod"`
}

// roundOutcome is an outcome of round.json.
type roundOutcome struct {
	driver.Outcome
	Common        [2]float64 `json:"common_rates"`
	CommonFlagged [2]bool    `json:"common_flagged"`
	Resident      int64      `json:"working_set_pages"`
	PageBytes     int64      `json:"page_bytes"`
}

// blocksFile is what the table reads of cmd/drive's blocks.json.
type blocksFile struct {
	Kind   string `json:"kind"`
	Blocks []struct {
		Number   int                   `json:"number"`
		Held     bool                  `json:"held"`
		Outcomes []driver.BlockOutcome `json:"outcomes"`
	} `json:"blocks"`
}

// selFile is what the table reads of cmd/selection's output.
type selFile struct {
	Model    string `json:"model"`
	Tier     string `json:"tier"`
	Code     string `json:"code"`
	Selected *struct {
		Config string `json:"config"`
	} `json:"selected"`
	MeanNS int64 `json:"mean_ns"`
	Stages map[string]struct {
		Median int64 `json:"median_ns"`
		Min    int64 `json:"min_ns"`
		Max    int64 `json:"max_ns"`
	} `json:"stages"`
	B *struct {
		Loss   float64 `json:"loss"`
		Low    float64 `json:"low"`
		High   float64 `json:"high"`
		Build1 float64 `json:"build1"`
		Above  bool    `json:"above_delta"`
	} `json:"b"`
	None        bool    `json:"none"`
	ExactNDCG10 float64 `json:"exact_ndcg10"`
}

func (s selFile) served() string {
	if s.Selected == nil {
		return ""
	}
	return s.Model + " " + s.Tier + " " + s.Selected.Config
}

// round is one round's files.
type round struct {
	roundDir
	machine  machineFile
	outcomes []roundOutcome // round.json's, if any
	blocks   *blocksFile    // blocks.json's, if any
	// unsteady: reference.json marks the round's last set of reference
	// runs as not steady (D062).
	unsteady bool
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}

func readRound(rd roundDir) (*round, error) {
	r := &round{roundDir: rd}
	if err := readJSON(filepath.Join(rd.dir, "machine.json"), &r.machine); err != nil {
		return nil, err
	}
	var rj struct {
		Outcomes []roundOutcome `json:"outcomes"`
	}
	switch err := readJSON(filepath.Join(rd.dir, "round.json"), &rj); {
	case err == nil:
		r.outcomes = rj.Outcomes
	case !errors.Is(err, fs.ErrNotExist):
		return nil, err
	}
	var ref struct {
		Unsteady bool `json:"reference_unsteady"`
	}
	switch err := readJSON(filepath.Join(rd.dir, "reference.json"), &ref); {
	case err == nil:
		r.unsteady = ref.Unsteady
	case !errors.Is(err, fs.ErrNotExist):
		return nil, err
	}
	var bf blocksFile
	switch err := readJSON(filepath.Join(rd.dir, "blocks.json"), &bf); {
	case err == nil:
		r.blocks = &bf
	case !errors.Is(err, fs.ErrNotExist):
		return nil, err
	}
	if len(r.machine.Assignment.Server) == 0 {
		return nil, fmt.Errorf("%s: machine.json has no server vCPUs", rd.dir)
	}
	return r, nil
}

// servedRun is a measured run that counts: the attempt dir/<name>.json
// names.
type servedRun struct {
	p50, p99, p999 *float64
	requests       int
	rssKB          *int64
	flagged        bool
}

// countedRuns reads the runs of dir that count, each from <name>.json and
// the attempt it names; a run invalid three times has none and is left out.
func countedRuns(dir string) ([]servedRun, error) {
	names, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil {
		return nil, err
	}
	var out []servedRun
	for _, path := range names {
		base := strings.TrimSuffix(path, ".json")
		if _, err := os.Stat(base + "-1"); err != nil {
			continue // not a measured run's record
		}
		var m driver.Measured
		if err := readJSON(path, &m); err != nil {
			return nil, err
		}
		if m.Counted == 0 {
			continue
		}
		sub := fmt.Sprintf("%s-%d", base, m.Counted)
		var pr driver.Run
		if err := readJSON(filepath.Join(sub, "probe.json"), &pr); err != nil {
			return nil, err
		}
		var sum struct {
			Requests int      `json:"requests"`
			P999ms   *float64 `json:"p999_ms"`
			AnonKB   *int64   `json:"anon_kb"`
			FileKB   *int64   `json:"file_kb"`
		}
		if err := readJSON(filepath.Join(sub, "load", "summary.json"), &sum); err != nil {
			return nil, err
		}
		r := servedRun{p50: pr.P50ms, p99: pr.P99ms, requests: sum.Requests, flagged: m.Flagged}
		// p99.9 only from windows of at least 10,000 requests; cmd/load
		// leaves out an infinite one too.
		if sum.Requests >= 10000 {
			r.p999 = sum.P999ms
			if r.p999 == nil {
				inf := math.Inf(1)
				r.p999 = &inf
			}
		}
		if sum.AnonKB != nil && sum.FileKB != nil {
			kb := *sum.AnonKB + *sum.FileKB
			r.rssKB = &kb
		}
		out = append(out, r)
	}
	return out, nil
}

// median is the middle value of v, or the mean of the two middle ones.
func median(v []float64) float64 {
	s := slices.Sorted(slices.Values(v))
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// spread prints the median of v [min, max] with format f; an infinite
// value prints as ∞.
func spread(v []float64, f string) string {
	num := func(x float64) string {
		if math.IsInf(x, 1) {
			return "∞"
		}
		return fmt.Sprintf(f, x)
	}
	if len(v) == 1 {
		return num(v[0])
	}
	return fmt.Sprintf("%s [%s, %s]", num(median(v)), num(slices.Min(v)), num(slices.Max(v)))
}

// latencies prints the runs' figures at one common rate: the median of the
// runs that count [min, max] of each, an infinite p99 as ∞; p99.9 with
// p999 only when every run's window held 10,000 requests. A run that
// counts flagged, or flagged as round.json records it, marks the figure
// with *.
func latencies(runs []servedRun, rate float64, p999, flagged bool) string {
	if len(runs) == 0 {
		return fmt.Sprintf("%.0f/s: invalid", rate)
	}
	var p50, p99, p99_9 []float64
	for _, r := range runs {
		p50, p99 = append(p50, ms(r.p50)), append(p99, ms(r.p99))
		if r.p999 != nil {
			p99_9 = append(p99_9, *r.p999)
		}
		flagged = flagged || r.flagged
	}
	s := fmt.Sprintf("%.0f/s: %s / %s", rate, spread(p50, "%.2f"), spread(p99, "%.2f"))
	if p999 {
		if len(p99_9) == len(runs) {
			s += " / " + spread(p99_9, "%.2f")
		} else {
			s += " / –"
		}
	}
	if flagged {
		s += " *"
	}
	if len(runs) < 3 {
		s += fmt.Sprintf(" (%d runs)", len(runs))
	}
	return s
}

// ms is a latency in ms, a nil one infinite.
func ms(v *float64) float64 {
	if v == nil {
		return math.Inf(1)
	}
	return *v
}

// perVCPU is a capacity per server vCPU, as the tables print it: with *
// when flagged, ≥ when at least the ceiling, and the highest lower rate
// that missed the SLO, if any; or the reason it has none.
func perVCPU(o driver.Outcome, vcpus int) string {
	if o.Capacity <= 0 {
		if strings.Contains(o.Reason, "no capacity") {
			return o.Reason
		}
		if o.Reason != "" {
			return "no capacity: " + o.Reason
		}
		return "no capacity"
	}
	s := fmt.Sprintf("%.1f", o.Capacity/float64(vcpus))
	if o.AtLeast {
		s = "≥ " + s
	}
	if o.Flagged {
		s += " *"
	}
	if m := o.Missed(); m > 0 {
		s += fmt.Sprintf(" (missed its SLO at %.1f)", m/float64(vcpus))
	}
	return s
}

// servingTables writes the R1 and R2 tables of BENCHMARKS' Results that
// this system's files fill.
func servingTables(text string, f servingFiles) (string, error) {
	var rounds []*round
	for _, rd := range f.rounds {
		r, err := readRound(rd)
		if err != nil {
			return "", err
		}
		rounds = append(rounds, r)
	}
	var price *priceFile
	if f.price != "" {
		price = &priceFile{}
		if err := readJSON(f.price, price); err != nil {
			return "", err
		}
		if _, ok := price.Types["cpu3g"]; !ok || price.ReadAt == "" {
			return "", fmt.Errorf("%s: no cpu3g price or no read_at", f.price)
		}
	}
	sels, err := readSels(f.sel)
	if err != nil {
		return "", err
	}
	build1, err := readBuilds(f.builds)
	if err != nil {
		return "", err
	}
	var r1 *round
	for _, r := range rounds {
		if r.name == "R1" {
			r1 = r
		}
	}
	tables := []struct {
		name string
		fill func() (string, error)
	}{
		{"serving-environment", func() (string, error) { return environmentTable(rounds, price), nil }},
		{"serving-stages", func() (string, error) { return stagesTable(sels), nil }},
		{"serving-dense", func() (string, error) { return denseServedTable(sels, r1, build1) }},
		{"serving-e2e", func() (string, error) { return e2eTable(sels, r1, price) }},
		{"serving-headline", func() (string, error) { return headlineTable(rounds, r1) }},
		{"serving-invalid", func() (string, error) { return invalidTable(rounds) }},
	}
	for _, t := range tables {
		table, err := t.fill()
		if err != nil {
			return "", fmt.Errorf("%s: %w", t.name, err)
		}
		if text, err = splice(text, t.name, table); err != nil {
			return "", err
		}
	}
	return text, nil
}

func readSels(dir string) ([]selFile, error) {
	if dir == "" {
		return nil, nil
	}
	paths, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil {
		return nil, err
	}
	var out []selFile
	seen := map[string]string{}
	for _, p := range paths {
		var s selFile
		if err := readJSON(p, &s); err != nil {
			return nil, err
		}
		key := s.Model + " " + s.Tier + " " + s.Code
		if prev, ok := seen[key]; ok {
			return nil, fmt.Errorf("%s and %s are both the selection of %s", prev, p, key)
		}
		seen[key] = p
		out = append(out, s)
	}
	codeRank := map[string]int{"float32": 0, "int8": 1, "binary": 2}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Model != out[j].Model {
			return out[i].Model < out[j].Model
		}
		return codeRank[out[i].Code] < codeRank[out[j].Code]
	})
	return out, nil
}

// readBuilds returns each model's time of graph 1, from cmd/build's
// outputs in dir.
func readBuilds(dir string) (map[string]float64, error) {
	out := map[string]float64{}
	if dir == "" {
		return out, nil
	}
	paths, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil {
		return nil, err
	}
	for _, p := range paths {
		var b struct {
			Model  string `json:"model"`
			Graphs []struct {
				Seed    uint64  `json:"seed"`
				Seconds float64 `json:"seconds"`
			} `json:"graphs"`
		}
		if err := readJSON(p, &b); err != nil {
			return nil, err
		}
		for _, g := range b.Graphs {
			if g.Seed != 1 {
				continue
			}
			if _, ok := out[b.Model]; ok {
				return nil, fmt.Errorf("%s: a second build 1 of %s", p, b.Model)
			}
			out[b.Model] = g.Seconds
		}
	}
	return out, nil
}

func environmentTable(rounds []*round, price *priceFile) string {
	var t strings.Builder
	t.WriteString("| Round | Pod | CPU model | vCPUs | SMT pairs | Kernel | Memory | Price per vCPU-hour, read at |\n|---|---|---|---|---|---|---|---|\n")
	for _, r := range rounds {
		m := r.machine.Machine
		pod := r.machine.Pod["RUNPOD_POD_ID"]
		if pod == "" {
			pod = "–"
		}
		pairs := map[string]bool{}
		for _, s := range m.Siblings {
			if strings.ContainsAny(s, ",-") {
				pairs[s] = true
			}
		}
		smt := "none visible"
		if len(pairs) > 0 {
			smt = fmt.Sprint(len(pairs))
		}
		cost := "–"
		if price != nil {
			cost = fmt.Sprintf("%.4f USD (cpu3g), %s", price.Types["cpu3g"].USD, price.ReadAt)
		}
		fmt.Fprintf(&t, "| %s | %s | %s | %d | %s | %s | %.1f GiB | %s |\n", r.name, pod, m.CPUModel, len(m.CPUs), smt, m.Kernel, float64(m.MemTotalKB)/(1<<20), cost)
	}
	// A round whose reference runs were still not steady in their last set
	// (D062).
	for _, r := range rounds {
		if r.unsteady {
			fmt.Fprintf(&t, "\n%s's reference runs were still not steady in their third set; its references are that set's medians.\n", r.name)
		}
	}
	// Host identifiers (D046): a pair of rounds is shown on different hosts
	// only by an identifier both read and that differs.
	for i := range rounds {
		for j := i + 1; j < len(rounds); j++ {
			a, b := rounds[i].machine.Machine.Host, rounds[j].machine.Machine.Host
			differ := false
			for k, v := range a {
				// The hostname is the container's, its own on every pod.
				if k == "hostname" {
					continue
				}
				if w, ok := b[k]; ok && v != "" && w != "" && v != w {
					differ = true
				}
			}
			if !differ {
				fmt.Fprintf(&t, "\nNo identifier of the host shows that %s and %s ran on different hosts.\n", rounds[i].name, rounds[j].name)
			}
		}
	}
	return t.String()
}

func ms3(ns int64) string { return fmt.Sprintf("%.3f", float64(ns)/1e6) }

func stagesTable(sels []selFile) string {
	var t strings.Builder
	t.WriteString("| Model | Exact nDCG@10 | Configuration | Encode | BM25 | HNSW | Fusion | Total |\n|---|---|---|---|---|---|---|---|\n")
	for _, s := range sels {
		if s.Tier != "e2e" || s.Selected == nil {
			continue
		}
		fmt.Fprintf(&t, "| %s | %.4f | %s |", s.Model, s.ExactNDCG10, s.Selected.Config)
		for _, st := range []string{"encode", "bm25", "hnsw", "fusion", "total"} {
			v, ok := s.Stages[st]
			if !ok {
				t.WriteString(" – |")
				continue
			}
			fmt.Fprintf(&t, " %s [%s, %s] |", ms3(v.Median), ms3(v.Min), ms3(v.Max))
		}
		t.WriteString("\n")
	}
	return t.String()
}

func lossB(s selFile) (loss, build1 string) {
	if s.B == nil {
		return "–", "–"
	}
	loss = fmt.Sprintf("%.4f [%.4f, %.4f]", s.B.Loss, s.B.Low, s.B.High)
	if s.B.Above {
		loss += " above δ"
	}
	return loss, fmt.Sprintf("%.4f", s.B.Build1)
}

// served returns R1's outcome of the configuration that s selects.
func (r *round) served(s selFile) *roundOutcome {
	if r == nil || s.served() == "" {
		return nil
	}
	for i := range r.outcomes {
		if r.outcomes[i].Served == s.served() {
			return &r.outcomes[i]
		}
	}
	return nil
}

// loadCells are a served configuration's cells of R1: throughput per
// vCPU, the figures at its common rates, RSS at the lower rate and the
// working set.
type loadCells struct {
	perVCPU, latency, rss, workingSet string
	thr                               float64 // per vCPU, 0 when none
	wsBytes                           float64
	flagged                           bool // the capacity
}

func (r *round) loadCells(o *roundOutcome, p999 bool) (loadCells, error) {
	if o == nil {
		return loadCells{perVCPU: "not served", latency: "–", rss: "–", workingSet: "–"}, nil
	}
	vcpus := len(r.machine.Assignment.Server)
	c := loadCells{perVCPU: perVCPU(o.Outcome, vcpus), flagged: o.Flagged}
	switch {
	case o.Capacity > 0 && o.AtLeast:
		c.thr = math.Inf(1) // no cost from a lower bound of the capacity
	case o.Capacity > 0:
		c.thr = o.Capacity / float64(vcpus)
	}
	var lat []string
	var rss []float64
	for i, rate := range o.Common {
		runs, err := countedRuns(filepath.Join(r.dir, o.Name, fmt.Sprintf("common-%s-%d", o.CommonGroup, i+1)))
		if err != nil {
			return c, err
		}
		lat = append(lat, latencies(runs, rate, p999, o.CommonFlagged[i]))
		if i == 0 {
			for _, run := range runs {
				if run.rssKB != nil {
					rss = append(rss, float64(*run.rssKB)/1024)
				}
			}
		}
	}
	c.latency = strings.Join(lat, "; ")
	c.rss = "–"
	if len(rss) > 0 {
		c.rss = spread(rss, "%.0f") + " MiB"
	}
	c.workingSet = "–"
	if o.PageBytes > 0 {
		c.wsBytes = float64(o.Resident * o.PageBytes)
		c.workingSet = fmt.Sprintf("%.0f MiB", c.wsBytes/(1<<20))
		// The working-set run runs once and is exempt from the page-fault
		// rule, so a flag in its record marks it whatever faults it names.
		var ws driver.Run
		if err := readJSON(filepath.Join(r.dir, o.Name, "working-set", "probe.json"), &ws); err != nil {
			return c, err
		}
		if len(ws.Flags) > 0 {
			c.workingSet += " *"
		}
	}
	return c, nil
}

func denseServedTable(sels []selFile, r1 *round, build1 map[string]float64) (string, error) {
	var t strings.Builder
	t.WriteString("| Model | Exact nDCG@10 | Code | ef | Loss on B [95%] | Loss of build 1 on B | Mean ms, one thread | Throughput per vCPU | p50 / p99 at the common rates | RSS | Working set | Build 1, s |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
	for _, s := range sels {
		if s.Tier != "dense" {
			continue
		}
		b1 := "–"
		if v, ok := build1[s.Model]; ok {
			b1 = fmt.Sprintf("%.0f", v)
		}
		if s.Selected == nil {
			fmt.Fprintf(&t, "| %s | %.4f | %s | no configuration within δ on A | – | – | – | – | – | – | – | %s |\n", s.Model, s.ExactNDCG10, s.Code, b1)
			continue
		}
		c, err := selection.ParseConfig(s.Selected.Config)
		if err != nil {
			return "", err
		}
		loss, l1 := lossB(s)
		mean := "–"
		if s.MeanNS > 0 {
			mean = ms3(s.MeanNS)
		}
		lc, err := r1.loadCells(r1.served(s), false)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&t, "| %s | %.4f | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |\n", s.Model, s.ExactNDCG10, s.Code, c.EF, loss, l1, mean, lc.perVCPU, lc.latency, lc.rss, lc.workingSet, b1)
	}
	return t.String(), nil
}

// usd prints dollars per million queries at cpu3g's price and at the
// cheapest type whose memory for the server's vCPUs holds the working set.
func usd(price *priceFile, thr, wsBytes float64, vcpus int) string {
	if price == nil || thr <= 0 {
		return "–"
	}
	if math.IsInf(thr, 1) {
		return "– (capacity at least the ceiling)"
	}
	per := func(p float64) float64 { return 1e6 * p / (3600 * thr) }
	s := fmt.Sprintf("%.4f (cpu3g)", per(price.Types["cpu3g"].USD))
	if wsBytes <= 0 {
		return s
	}
	best, bestUSD := "", math.Inf(1)
	for _, name := range costTypes {
		ty, ok := price.Types[name]
		if !ok || ty.GB*float64(vcpus)*1e9 < wsBytes {
			continue
		}
		if ty.USD < bestUSD {
			best, bestUSD = name, ty.USD
		}
	}
	if best == "" {
		return s + "; no type holds the working set"
	}
	return s + fmt.Sprintf("; %.4f (%s)", per(bestUSD), best)
}

func e2eTable(sels []selFile, r1 *round, price *priceFile) (string, error) {
	var t strings.Builder
	t.WriteString("| Model | Exact nDCG@10 | Encoder | Configuration | Loss on B [95%] | Throughput per vCPU | p50 / p99 / p99.9 at the common rates | RSS | Working set | USD per million queries |\n|---|---|---|---|---|---|---|---|---|---|\n")
	for _, s := range sels {
		if s.Tier != "e2e" {
			continue
		}
		if s.Selected == nil {
			fmt.Fprintf(&t, "| %s | %.4f | – | no configuration within δ on A | – | – | – | – | – | – |\n", s.Model, s.ExactNDCG10)
			continue
		}
		c, err := selection.ParseConfig(s.Selected.Config)
		if err != nil {
			return "", err
		}
		loss, _ := lossB(s)
		lc, err := r1.loadCells(r1.served(s), true)
		if err != nil {
			return "", err
		}
		cost := "–"
		if r1 != nil {
			cost = usd(price, lc.thr, lc.wsBytes, len(r1.machine.Assignment.Server))
			if lc.flagged && cost != "–" {
				cost += " *"
			}
		}
		fmt.Fprintf(&t, "| %s | %.4f | %s | %s | %s | %s | %s | %s | %s | %s |\n", s.Model, s.ExactNDCG10, c.Encoder, s.Selected.Config, loss, lc.perVCPU, lc.latency, lc.rss, lc.workingSet, cost)
	}
	return t.String(), nil
}

// headline reports whether a served name is a headline configuration:
// each model's end-to-end configuration and BGE-base's float32 dense one.
func headline(served string) bool {
	f := strings.Fields(served)
	if len(f) != 3 {
		return false
	}
	return f[1] == "e2e" || (f[0] == bgeBase && f[1] == "dense" && strings.HasPrefix(f[2], "float32-float32-"))
}

// blockFigure is one held block's figures of a configuration.
type blockFigure struct {
	pod      string
	thr, p99 float64 // NaN when the block gives none
}

func headlineTable(rounds []*round, r1 *round) (string, error) {
	var t strings.Builder
	t.WriteString("| Configuration | R1 | R2 | R2 minus R1 |\n|---|---|---|---|\n")
	if r1 == nil {
		return t.String(), nil
	}
	// R1's lower common rate of each headline configuration: R2's p99 is
	// taken at that rate, whichever group of R2's plan runs it.
	lower := map[string]float64{}
	for _, o := range r1.outcomes {
		lower[o.Served] = o.Common[0]
	}
	// R2's held blocks, by served name; a pod on another CPU model than
	// R1's is left out (Machine), and a block given twice is an error.
	figs := map[string][]blockFigure{}
	var notes []string
	seenBlock := map[int]string{}
	for _, r := range rounds {
		if !strings.HasPrefix(r.name, "R2") || r.blocks == nil || r.blocks.Kind != "served" {
			continue
		}
		if m, m1 := r.machine.Machine.CPUModel, r1.machine.Machine.CPUModel; m != m1 {
			notes = append(notes, fmt.Sprintf("%s ran on %s, not R1's %s: its blocks are left out of this table.", r.name, m, m1))
			continue
		}
		vcpus := float64(len(r.machine.Assignment.Server))
		for _, b := range r.blocks.Blocks {
			if !b.Held {
				continue
			}
			if prev, ok := seenBlock[b.Number]; ok {
				return "", fmt.Errorf("block %d held in both %s and %s", b.Number, prev, r.name)
			}
			seenBlock[b.Number] = r.name
			inBlock := map[string]bool{}
			for _, o := range b.Outcomes {
				if !headline(o.Served) {
					continue
				}
				if inBlock[o.Served] {
					return "", fmt.Errorf("%s block %d: %s twice", r.name, b.Number, o.Served)
				}
				inBlock[o.Served] = true
				f := blockFigure{pod: r.name, thr: math.NaN(), p99: math.NaN()}
				if o.Capacity > 0 && !o.AtLeast && !o.Flagged {
					f.thr = o.Capacity / vcpus
				}
				rate, ok := lower[o.Served]
				for _, c := range o.Common {
					if ok && math.Abs(c.Rate-rate) <= 1e-9*rate {
						if c.Valid && !c.Flagged && c.P99ms != nil {
							f.p99 = *c.P99ms
						}
						break
					}
				}
				figs[o.Served] = append(figs[o.Served], f)
			}
		}
	}
	for i := range r1.outcomes {
		o := &r1.outcomes[i]
		if !headline(o.Served) {
			continue
		}
		vcpus := len(r1.machine.Assignment.Server)
		thr1, why1 := math.NaN(), ""
		switch {
		case o.Flagged:
			why1 = "R1 flagged"
		case o.AtLeast:
			why1 = "R1 at least the ceiling"
		case o.Capacity > 0:
			thr1 = o.Capacity / float64(vcpus)
		default:
			why1 = "R1 has no capacity"
		}
		runs, err := countedRuns(filepath.Join(r1.dir, o.Name, fmt.Sprintf("common-%s-1", o.CommonGroup)))
		if err != nil {
			return "", err
		}
		var p99s []float64
		for _, r := range runs {
			p99s = append(p99s, ms(r.p99))
		}
		p991, why2 := math.NaN(), ""
		cell1 := perVCPU(o.Outcome, vcpus) + "; "
		if len(runs) == 0 {
			cell1 += "p99 invalid"
			why2 = "R1 invalid"
		} else {
			cell1 += spread(p99s, "%.2f") + " ms"
			if len(runs) < 3 {
				cell1 += fmt.Sprintf(" (%d runs)", len(runs))
			}
			if o.CommonFlagged[0] {
				cell1 += " *"
				why2 = "R1 flagged"
			} else if m := median(p99s); math.IsInf(m, 1) {
				why2 = "R1 infinite"
			} else {
				p991 = m
			}
		}
		thrs, p99b := blockSeries(figs[o.Served], func(f blockFigure) float64 { return f.thr }), blockSeries(figs[o.Served], func(f blockFigure) float64 { return f.p99 })
		cell2 := r2Cell(thrs, "%.1f", "") + "; " + r2Cell(p99b, "%.2f", " ms")
		d1, err := diffCell(thrs, thr1, why1, "%.1f")
		if err != nil {
			return "", err
		}
		d2, err := diffCell(p99b, p991, why2, "%.2f")
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&t, "| %s | %s | %s | %s; %s |\n", o.Served, cell1, cell2, d1, d2)
	}
	for _, n := range notes {
		fmt.Fprintf(&t, "\n%s\n", n)
	}
	return t.String(), nil
}

// series is one figure over the held blocks: the values the blocks give,
// by pod in order, and how many blocks gave none.
type series struct {
	values []float64
	pods   map[string][]float64
	order  []string
	left   int
}

func blockSeries(figs []blockFigure, get func(blockFigure) float64) series {
	s := series{pods: map[string][]float64{}}
	for _, f := range figs {
		v := get(f)
		if math.IsNaN(v) {
			s.left++
			continue
		}
		if _, ok := s.pods[f.pod]; !ok {
			s.order = append(s.order, f.pod)
		}
		s.values = append(s.values, v)
		s.pods[f.pod] = append(s.pods[f.pod], v)
	}
	return s
}

// r2Cell prints the median over the blocks [the lowest and highest of the
// pods' medians], the number of blocks, and how many gave none.
func r2Cell(s series, f, unit string) string {
	if len(s.values) == 0 {
		if s.left > 0 {
			return fmt.Sprintf("none of %d blocks", s.left)
		}
		return "–"
	}
	var meds []float64
	for _, p := range s.order {
		meds = append(meds, median(s.pods[p]))
	}
	c := fmt.Sprintf(f+unit+" [pods "+f+" to "+f+"], %d blocks", median(s.values), slices.Min(meds), slices.Max(meds), len(s.values))
	if s.left > 0 {
		c += fmt.Sprintf(", %d without", s.left)
	}
	return c
}

// diffCell prints R2 minus R1 by D046: the mean over the blocks of the
// block's figure minus R1's [95% interval], not resolved below
// selection.MinBlocks blocks. Without R1's figure it prints why1.
func diffCell(s series, r1 float64, why1, f string) (string, error) {
	switch {
	case math.IsNaN(r1):
		return why1, nil
	case len(s.values) == 0:
		return "–", nil
	}
	y := make([]float64, len(s.values))
	for i := range y {
		y[i] = r1
	}
	c, err := selection.CompareBlocks(s.values, y)
	if err != nil {
		return "", err
	}
	if !c.Resolved {
		return fmt.Sprintf("not resolved (%d blocks)", c.Blocks), nil
	}
	return fmt.Sprintf(f+" ["+f+", "+f+"]", c.Mean, c.Low, c.High), nil
}

// invalidTable lists every run invalid three times, with the reasons its
// attempts gave.
func invalidTable(rounds []*round) (string, error) {
	var t strings.Builder
	t.WriteString("| Round | Configuration | Rate | Reason |\n|---|---|---|---|\n")
	for _, r := range rounds {
		var rows []string
		err := filepath.WalkDir(r.dir, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".json") {
				return err
			}
			base := strings.TrimSuffix(path, ".json")
			if _, err := os.Stat(base + "-1"); err != nil {
				return nil
			}
			var m driver.Measured
			if err := readJSON(path, &m); err != nil {
				return err
			}
			// Invalid three times; a throttled run that voided its block
			// ran once and is not.
			if m.Counted != 0 || m.Attempts != driver.Attempts || m.Void {
				return nil
			}
			var reasons []string
			rate := 0.0
			for a := 1; a <= m.Attempts; a++ {
				var pr driver.Run
				if err := readJSON(filepath.Join(fmt.Sprintf("%s-%d", base, a), "probe.json"), &pr); err != nil {
					return err
				}
				rate = pr.Rate
				for _, why := range pr.Invalid {
					if !slices.Contains(reasons, why) {
						reasons = append(reasons, why)
					}
				}
			}
			rel, err := filepath.Rel(r.dir, path)
			if err != nil {
				return err
			}
			where, cfg := r.name, ""
			parts := strings.Split(filepath.ToSlash(rel), "/")
			for len(parts) > 1 && (strings.HasPrefix(parts[0], "block-") || strings.HasPrefix(parts[0], "try-")) {
				where += ", " + strings.Replace(parts[0], "-", " ", 1)
				parts = parts[1:]
			}
			cfg = parts[0]
			rows = append(rows, fmt.Sprintf("| %s | %s | %.0f/s | %s |\n", where, cfg, rate, strings.Join(reasons, "; ")))
			return nil
		})
		if err != nil {
			return "", err
		}
		for _, row := range rows {
			t.WriteString(row)
		}
	}
	return t.String(), nil
}
