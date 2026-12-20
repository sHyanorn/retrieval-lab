package eval

import (
	"bufio"
	"math"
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
// pairedT in the same trials: 4,000 at each of 6, 10, 20, 30, 50 and 100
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
				_, tHi := pairedT(d, zero)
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
	// The probe's bootstrap fails as often as before this measurement.
	for i, want := range []int{197, 138, 178, 148, 122, 131} {
		if got := fails[0][i][0]; got != want {
			t.Errorf("probe, n=%d: bootstrap fails %d trials, want %d", sizes[i], got, want)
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

// pairedT is the paired t interval of the mean of a[i] − b[i]: the mean
// plus and minus the 0.975 quantile of Student's t distribution with n − 1
// degrees of freedom times s/√n, s the standard deviation of the
// differences with n − 1 in its denominator.
func pairedT(a, b []float64) (lo, hi float64) {
	n := float64(len(a))
	var sum, ss float64
	for i := range a {
		sum += a[i] - b[i]
	}
	mean := sum / n
	for i := range a {
		ss += (a[i] - b[i] - mean) * (a[i] - b[i] - mean)
	}
	h := tQuantile975(len(a)-1) * math.Sqrt(ss/(n-1)/n)
	return mean - h, mean + h
}

// tQuantile975 is the 0.975 quantile of Student's t distribution with df
// degrees of freedom, the t at which P(|T| < t) is 0.95, by bisection on
// that probability's finite series for an integer df (Abramowitz and
// Stegun, 26.7.3 and 26.7.4).
func tQuantile975(df int) float64 {
	within := func(t float64) float64 {
		theta := math.Atan(t / math.Sqrt(float64(df)))
		s, c := math.Sin(theta), math.Cos(theta)
		sum, term := 0.0, 1.0
		for k := 1 + df%2; k < df; k += 2 {
			sum += term
			term *= c * c * float64(k) / float64(k+1)
		}
		if df%2 == 0 {
			return s * sum
		}
		return 2 / math.Pi * (theta + s*c*sum)
	}
	lo, hi := 0.0, 16.0
	for {
		mid := (lo + hi) / 2
		if mid == lo || mid == hi {
			return hi
		}
		if within(mid) < 0.95 {
			lo = mid
		} else {
			hi = mid
		}
	}
}

// The quantiles of Student's t at 0.975 to within 2e-15 relatively for 9
// degrees of freedom and fewer, from mpmath's incomplete beta function at 40
// digits, and to within 4e-13 up to 3,451, NQ's queries less one.
func TestTQuantile975(t *testing.T) {
	for _, c := range []struct {
		df   int
		want float64
		tol  float64
	}{
		{1, 12.70620473617470464602168, 2e-15}, {2, 4.302652729749463852320944, 2e-15}, {5, 2.570581835636315514696246, 2e-15},
		{9, 2.26215716279820554260777, 2e-15}, {29, 2.045229642132704298193772, 1e-14}, {99, 1.984216951586417495104622, 1e-14},
		{3451, 1.960651637198245935556104, 4e-13},
	} {
		if got := tQuantile975(c.df); math.Abs(got-c.want) > c.tol*c.want {
			t.Errorf("tQuantile975(%d) = %v, want %v", c.df, got, c.want)
		}
	}
}
