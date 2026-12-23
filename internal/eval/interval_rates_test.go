package eval

import (
	"bufio"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
)

// TestIntervalFalsePositiveRates measures how often the rule on the mean of
// cmd/gate fails a candidate equal in quality to the baseline, the upper end
// of the 95% interval of the change below 0, with PairedInterval and with
// PairedTInterval in the same trials: 4,000 at each of 6, 10, 20, 30, 50 and 100
// queries, in two setups (D079). It takes minutes, so it runs only with
// RL_INTERVAL_RATES set:
//
//	RL_INTERVAL_RATES=1 go test -run TestIntervalFalsePositiveRates -v ./internal/eval
func TestIntervalFalsePositiveRates(t *testing.T) {
	if os.Getenv("RL_INTERVAL_RATES") == "" {
		t.Skip("set RL_INTERVAL_RATES to measure the rates of D079")
	}
	sizes := []int{6, 10, 20, 30, 50, 100}
	// trials draws the changes of 4,000 trials at each size, the sizes in
	// order, from draw.
	trials := func(draw func(n int) []float64) [][][]float64 {
		out := make([][][]float64, len(sizes))
		for i, n := range sizes {
			for range 4000 {
				out[i] = append(out[i], draw(n))
			}
		}
		return out
	}
	// The probe: a query's change is 0 with probability 0.6 and otherwise
	// uniform on [-1, 1).
	r := rand.New(rand.NewPCG(9, 9))
	probe := trials(func(n int) []float64 {
		d := make([]float64, n)
		for i := range d {
			if r.Float64() >= 0.6 {
				d[i] = r.Float64()*2 - 1
			}
		}
		return d
	})
	// SciFact: a query's change is drawn with replacement from its 300
	// changes from the flat run to the multifield run, and the same trials
	// with each change negated give those from the multifield run to the
	// flat one.
	changes := scifactChanges(t)
	s := rand.New(rand.NewPCG(9, 10))
	up := trials(func(n int) []float64 {
		d := make([]float64, n)
		for i := range d {
			d[i] = changes[s.IntN(len(changes))]
		}
		return d
	})
	down := make([][][]float64, len(up))
	for i := range up {
		for _, d := range up[i] {
			neg := make([]float64, len(d))
			for j, x := range d {
				neg[j] = -x
			}
			down[i] = append(down[i], neg)
		}
	}
	setups := []struct {
		name   string
		trials [][][]float64
	}{{"probe", probe}, {"SciFact, flat to multifield", up}, {"SciFact, multifield to flat", down}}
	// fails[s][i] counts the trials of setup s at sizes[i] that each interval
	// fails, the bootstrap's and the t interval's.
	fails := make([][][2]int, len(setups))
	var mu sync.Mutex
	var wg sync.WaitGroup
	work := make(chan [3]int)
	for range runtime.NumCPU() {
		wg.Go(func() {
			for w := range work {
				d := setups[w[0]].trials[w[1]][w[2]]
				zero := make([]float64, len(d))
				_, boot := PairedInterval(d, zero, 10000)
				_, tHi := PairedTInterval(d, zero, 0.025)
				mu.Lock()
				if boot < 0 {
					fails[w[0]][w[1]][0]++
				}
				if tHi < 0 {
					fails[w[0]][w[1]][1]++
				}
				mu.Unlock()
			}
		})
	}
	for si, st := range setups {
		fails[si] = make([][2]int, len(sizes))
		for i := range sizes {
			for j := range st.trials[i] {
				work <- [3]int{si, i, j}
			}
		}
	}
	close(work)
	wg.Wait()
	for si, st := range setups {
		for i, n := range sizes {
			f := fails[si][i]
			t.Logf("%s, n=%d: bootstrap %d of 4000, %.2f%%; t %d of 4000, %.2f%%", st.name, n, f[0], 100*float64(f[0])/4000, f[1], 100*float64(f[1])/4000)
		}
	}
	// The counts D079 records, the bootstrap's and the t interval's.
	want := [][][2]int{
		{{197, 16}, {138, 47}, {178, 94}, {148, 95}, {122, 101}, {131, 115}},
		{{136, 7}, {129, 40}, {177, 66}, {189, 91}, {133, 89}, {125, 98}},
		{{136, 2}, {84, 15}, {178, 71}, {154, 79}, {145, 110}, {124, 104}},
	}
	for si, st := range setups {
		for i, n := range sizes {
			if fails[si][i] != want[si][i] {
				t.Errorf("%s, n=%d: %v trials fail, want %v", st.name, n, fails[si][i], want[si][i])
			}
		}
	}
}

// scifactChanges reads, from results/gate-interval/scifact.tsv, the change in
// nDCG@10 of each of SciFact's 300 test queries from its BM25 flat run to its
// multifield run, and subtracts their mean from the changes that are not 0,
// so that they sum to 0 and a query the two runs score alike stays at 0. The
// file's multifield nDCG@10 must be that of results/rerank/perquery.
func scifactChanges(t *testing.T) []float64 {
	t.Helper()
	f, err := os.Open(filepath.Join("..", "..", "results", "rerank", "perquery", "scifact.multifield.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	qs, err := ReadStageQueries(f)
	if err != nil {
		t.Fatal(err)
	}
	g, err := os.Open(filepath.Join("..", "..", "results", "gate-interval", "scifact.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close() //nolint:errcheck // read-only
	sc := bufio.NewScanner(g)
	if !sc.Scan() || sc.Text() != "qid\tflat\tmultifield" {
		t.Fatal("scifact.tsv: no header qid, flat, multifield")
	}
	var changes []float64
	sum, nonzero := 0.0, 0
	for sc.Scan() {
		f := strings.Split(sc.Text(), "\t")
		if len(f) != 3 || len(changes) >= len(qs) || f[0] != qs[len(changes)].QID {
			t.Fatalf("scifact.tsv line %d: %q", len(changes)+2, sc.Text())
		}
		flat, err1 := strconv.ParseFloat(f[1], 64)
		multi, err2 := strconv.ParseFloat(f[2], 64)
		if err1 != nil || err2 != nil || multi != qs[len(changes)].NDCG10 {
			t.Fatalf("scifact.tsv line %d: %q", len(changes)+2, sc.Text())
		}
		changes = append(changes, multi-flat)
		sum += multi - flat
		if multi != flat {
			nonzero++
		}
	}
	if err := sc.Err(); err != nil || len(changes) != 300 {
		t.Fatalf("scifact.tsv: %d queries, want 300; %v", len(changes), err)
	}
	for i, c := range changes {
		if c != 0 {
			changes[i] = c - sum/float64(nonzero)
		}
	}
	return changes
}
