package main

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// keepSelf is the dataset whose BM25 multifield run is also reranked with
// each query's own document kept (SPEC §4, Reranking, item 5).
const keepSelf = "arguana"

// hybridDepths are MiniLM's depths over the hybrid (item 5).
var hybridDepths = []int{10, 20, 50, 100}

// stage is one run's per-query measures, by query ID; nil if not run.
type stage map[string]eval.StageQuery

// readManifests reads the files <score file>.sha256 that cmd/rerank writes
// into dir: each file's name to its SHA-256. A name with two SHA-256s, as
// from first stages that changed between two rerankers' runs, is an error.
func readManifests(dir string) (map[string]string, error) {
	paths, err := filepath.Glob(filepath.Join(dir, "*.sha256"))
	if err != nil {
		return nil, err
	}
	sums := map[string]string{}
	for _, path := range paths {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		for line := range strings.Lines(string(raw)) {
			h, name, ok := strings.Cut(strings.TrimSuffix(line, "\n"), "  ")
			if !ok || len(h) != 64 {
				return nil, fmt.Errorf("%s: line %q is not \"SHA-256  NAME\"", path, line)
			}
			if old, ok := sums[name]; ok && old != h {
				return nil, fmt.Errorf("%s: %s has SHA-256 %s, another manifest %s", path, name, h, old)
			}
			sums[name] = h
		}
	}
	return sums, nil
}

// readStage reads dir/name.tsv as cmd/rerank writes it, nil if the file
// does not exist. Its SHA-256 must be the one in sums.
func readStage(dir, name string, sums map[string]string) (stage, error) {
	path := filepath.Join(dir, name+".tsv")
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	h := sha256.Sum256(raw)
	if want, ok := sums[name+".tsv"]; !ok || want != hex.EncodeToString(h[:]) {
		return nil, fmt.Errorf("%s: not the file its manifest in %s names", path, dir)
	}
	qs, err := eval.ReadStageQueries(bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	s := make(stage, len(qs))
	for _, q := range qs {
		if _, ok := s[q.QID]; ok {
			return nil, fmt.Errorf("%s: query %s twice", path, q.QID)
		}
		s[q.QID] = q
	}
	if len(s) == 0 {
		return nil, fmt.Errorf("%s: no query", path)
	}
	return s, nil
}

func ndcg(q eval.StageQuery) float64 { return q.NDCG10 }

func recall(i int) func(eval.StageQuery) float64 {
	return func(q eval.StageQuery) float64 { return q.Recall[i] }
}

// mean is the mean of f over the queries, summed in query ID order.
func (s stage) mean(f func(eval.StageQuery) float64) float64 {
	var sum float64
	for _, qid := range slices.Sorted(maps.Keys(s)) {
		sum += f(s[qid])
	}
	return sum / float64(len(s))
}

// cell prints the mean of f to four decimals, or "not run".
func (s stage) cell(f func(eval.StageQuery) float64) string {
	if s == nil {
		return "not run"
	}
	return fmt.Sprintf("%.4f", s.mean(f))
}

// diff is the difference in mean nDCG@10 of a minus b and the 95% interval
// of its paired bootstrap (SPEC §4, Fusion, item 3); both must hold the same
// queries.
type diff struct{ d, lo, hi float64 }

func paired(a, b stage) (diff, error) {
	if !slices.Equal(slices.Sorted(maps.Keys(a)), slices.Sorted(maps.Keys(b))) {
		return diff{}, errors.New("the two runs hold different queries")
	}
	var x, y []float64
	for _, qid := range slices.Sorted(maps.Keys(a)) {
		x, y = append(x, a[qid].NDCG10), append(y, b[qid].NDCG10)
	}
	lo, hi := eval.PairedInterval(x, y, 10000)
	return diff{a.mean(ndcg) - b.mean(ndcg), lo, hi}, nil
}

func (d diff) String() string { return fmt.Sprintf("%+.4f [%+.4f, %+.4f]", d.d, d.lo, d.hi) }

// gainCell prints a minus b, or "not run" if either is missing.
func gainCell(a, b stage) (string, error) {
	if a == nil || b == nil {
		return "not run", nil
	}
	d, err := paired(a, b)
	return d.String(), err
}

// outcome classifies an expected sign (SPEC §4, Reranking, item 9):
// confirmed when the interval lies wholly on the expected side of 0,
// contradicted when wholly on the other, unresolved when it holds 0.
func outcome(d diff, positive bool) string {
	lo, hi := d.lo, d.hi
	if !positive {
		lo, hi = -hi, -lo
	}
	switch {
	case lo > 0:
		return "confirmed"
	case hi < 0:
		return "contradicted"
	default:
		return "unresolved"
	}
}

// beirAgreement applies SPEC §4, Reranking, item 7 to the differences of a
// BM25 multifield run and of MiniLM over its top 100 from BEIR's values.
func beirAgreement(first, ce float64) string {
	switch {
	case math.Abs(first) > 0.005+5e-5:
		return "not applied"
	case math.Abs(ce) <= 0.005+5e-5:
		return "passes"
	default:
		return "fails"
	}
}

// nearestRank is the p-th percentile of sorted values by nearest rank.
func nearestRank(sorted []int64, p int) int64 {
	return sorted[max(0, (p*len(sorted)+99)/100-1)]
}

// stageNames are the per-query files of dataset d, without ".tsv" and the
// dataset's prefix.
func stageNames(d string) []string {
	names := []string{"multifield", "multifield.minilm-k100"}
	if d == keepSelf {
		names = append(names, "multifield-keepself", "multifield-keepself.minilm-k100")
	}
	names = append(names, "hybrid")
	for _, k := range hybridDepths {
		names = append(names, fmt.Sprintf("hybrid.minilm-k%d", k))
	}
	return append(names, "hybrid.gte-k20")
}

// firstLabels name the BM25 multifield first stages in the tables.
var firstLabels = map[string]string{"multifield": "BM25 multifield", "multifield-keepself": "BM25 multifield, keep-self"}

// rerankTables writes the tables of BM25 multifield and of reranking (SPEC
// §4) from the per-query files that cmd/rerank writes into dir,
// <dataset>.<first stage>.tsv and <dataset>.<first stage>.<reranker>-k<k>.tsv,
// BGE-base's per-query nDCG@10 in bge/<dataset>/exact.tsv, and the anchors:
// BEIR's in anchorsPath, Pyserini's multifield ones in mfAnchorsPath. A run
// without its file is "not run".
func rerankTables(text, anchorsPath, mfAnchorsPath, dir, bge string) (string, error) {
	beirRows, err := readTSV(anchorsPath, "dataset\tbm25\tbm25_ce")
	if err != nil {
		return "", err
	}
	mfRows, err := readTSV(mfAnchorsPath, "dataset\tndcg_cut_10\trecall_100")
	if err != nil {
		return "", err
	}
	sums, err := readManifests(dir)
	if err != nil {
		return "", err
	}
	runs := map[string]map[string]stage{} // by dataset and name
	for _, f := range slices.Concat(beirRows, mfRows) {
		d := f[0]
		if runs[d] != nil {
			continue
		}
		runs[d] = map[string]stage{}
		for _, name := range stageNames(d) {
			if runs[d][name], err = readStage(dir, d+"."+name, sums); err != nil {
				return "", err
			}
		}
		if runs[d]["bge"], err = readBGE(filepath.Join(bge, d, "exact.tsv")); err != nil {
			return "", err
		}
	}
	anchors := func(path string, f []string) (a [2]float64, err error) {
		var errs [2]error
		a[0], errs[0] = strconv.ParseFloat(f[1], 64)
		a[1], errs[1] = strconv.ParseFloat(f[2], 64)
		if err = errors.Join(errs[:]...); err != nil {
			err = fmt.Errorf("%s, %s: %w", path, f[0], err)
		}
		return a, err
	}

	var mf strings.Builder
	mf.WriteString("| Dataset | nDCG@10 Pyserini | here | Δ | Recall@100 Pyserini | here | Δ | agreement |\n|---|---|---|---|---|---|---|---|\n")
	for _, f := range mfRows {
		a, err := anchors(mfAnchorsPath, f)
		if err != nil {
			return "", err
		}
		s := runs[f[0]]["multifield"]
		if s == nil {
			fmt.Fprintf(&mf, "| %s | %.4f | not run |\n", f[0], a[0])
			continue
		}
		dn, dr := delta(s.mean(ndcg), a[0]), delta(s.mean(recall(3)), a[1])
		fmt.Fprintf(&mf, "| %s | %.4f | %.4f | %s | %.4f | %.4f | %s | %s |\n", f[0], a[0], s.mean(ndcg), signed(dn), a[1], s.mean(recall(3)), signed(dr), agreement(dn))
	}

	var be, hy, ga, ex, co strings.Builder
	be.WriteString("| Dataset | First stage | BM25 BEIR | here | Δ | Recall@100 here | BM25+CE BEIR | here | Δ | agreement |\n|---|---|---|---|---|---|---|---|---|---|\n")
	hy.WriteString("| Dataset | BGE-base exact | Hybrid | Recall@10 | Recall@20 | Recall@50 | Recall@100 | MiniLM k 10 | k 20 | k 50 | k 100 | gte k 20 |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
	ga.WriteString("| Dataset | MiniLM k 100 − BM25 multifield | MiniLM k 20 − hybrid | MiniLM k 100 − hybrid | gte k 20 − hybrid | MiniLM k 20 − BGE | MiniLM k 100 − BGE | gte k 20 − BGE | gte k 20 − MiniLM k 20 |\n|---|---|---|---|---|---|---|---|---|\n")
	for _, f := range beirRows {
		d, r := f[0], runs[f[0]]
		a, err := anchors(anchorsPath, f)
		if err != nil {
			return "", err
		}
		for _, first := range []string{"multifield", "multifield-keepself"} {
			if first == "multifield-keepself" && d != keepSelf {
				continue
			}
			s, ce := r[first], r[first+".minilm-k100"]
			if s == nil {
				fmt.Fprintf(&be, "| %s | %s | %.3f | not run |\n", d, firstLabels[first], a[0])
				continue
			}
			dFirst := delta(s.mean(ndcg), a[0])
			fmt.Fprintf(&be, "| %s | %s | %.3f | %.4f | %s | %.4f | %.3f | ", d, firstLabels[first], a[0], s.mean(ndcg), signed(dFirst), s.mean(recall(3)), a[1])
			if ce == nil {
				be.WriteString("not run | | |\n")
				continue
			}
			dCE := delta(ce.mean(ndcg), a[1])
			fmt.Fprintf(&be, "%.4f | %s | %s |\n", ce.mean(ndcg), signed(dCE), beirAgreement(dFirst, dCE))
		}

		h := r["hybrid"]
		fmt.Fprintf(&hy, "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", d, r["bge"].cell(ndcg), h.cell(ndcg),
			h.cell(recall(0)), h.cell(recall(1)), h.cell(recall(2)), h.cell(recall(3)),
			r["hybrid.minilm-k10"].cell(ndcg), r["hybrid.minilm-k20"].cell(ndcg), r["hybrid.minilm-k50"].cell(ndcg), r["hybrid.minilm-k100"].cell(ndcg), r["hybrid.gte-k20"].cell(ndcg))

		cells := []string{d}
		for _, p := range [][2]string{
			{"multifield.minilm-k100", "multifield"},
			{"hybrid.minilm-k20", "hybrid"}, {"hybrid.minilm-k100", "hybrid"}, {"hybrid.gte-k20", "hybrid"},
			{"hybrid.minilm-k20", "bge"}, {"hybrid.minilm-k100", "bge"}, {"hybrid.gte-k20", "bge"},
			{"hybrid.gte-k20", "hybrid.minilm-k20"},
		} {
			c, err := gainCell(r[p[0]], r[p[1]])
			if err != nil {
				return "", fmt.Errorf("%s, %s against %s: %w", d, p[0], p[1], err)
			}
			cells = append(cells, c)
		}
		ga.WriteString("| " + strings.Join(cells, " | ") + " |\n")
	}

	ex.WriteString("| Expectation | Difference [95%] | Outcome |\n|---|---|---|\n")
	for _, e := range []struct {
		text, dataset, a, b string
		positive            bool
	}{
		{"(a) MiniLM k 100 over the hybrid gains over the hybrid on NQ", "nq", "hybrid.minilm-k100", "hybrid", true},
		{"(b) MiniLM k 100 over the hybrid loses to the hybrid on ArguAna", "arguana", "hybrid.minilm-k100", "hybrid", false},
		{"(c) gte k 20 gains more over the hybrid than MiniLM k 20 on NQ: gte k 20 − MiniLM k 20", "nq", "hybrid.gte-k20", "hybrid.minilm-k20", true},
	} {
		a, b := runs[e.dataset][e.a], runs[e.dataset][e.b]
		if a == nil || b == nil {
			fmt.Fprintf(&ex, "| %s | not run | |\n", e.text)
			continue
		}
		d, err := paired(a, b)
		if err != nil {
			return "", fmt.Errorf("%s, %s against %s: %w", e.dataset, e.a, e.b, err)
		}
		fmt.Fprintf(&ex, "| %s | %s | %s |\n", e.text, d, outcome(d, e.positive))
	}

	co.WriteString("| Reranker | First stage | k | Dataset | Queries | Tokens per query, mean | p50 | p99 | GFLOP per query, mean |\n|---|---|---|---|---|---|---|---|---|\n")
	type costRow struct {
		reranker, first string
		k               int
	}
	rows := []costRow{{"MiniLM", "multifield", 100}, {"MiniLM", "multifield-keepself", 100}}
	for _, k := range hybridDepths {
		rows = append(rows, costRow{"MiniLM", "hybrid", k})
	}
	rows = append(rows, costRow{"gte", "hybrid", 20})
	for _, c := range rows {
		for _, f := range beirRows {
			d := f[0]
			if c.first == "multifield-keepself" && d != keepSelf {
				continue
			}
			label := cmp.Or(firstLabels[c.first], c.first)
			s := runs[d][fmt.Sprintf("%s.%s-k%d", c.first, strings.ToLower(c.reranker), c.k)]
			if s == nil {
				fmt.Fprintf(&co, "| %s | %s | %d | %s | not run |\n", c.reranker, label, c.k, d)
				continue
			}
			tokens := make([]int64, 0, len(s))
			var sum, flops int64
			for _, qid := range slices.Sorted(maps.Keys(s)) {
				tokens = append(tokens, s[qid].Tokens)
				sum += s[qid].Tokens
				flops += s[qid].FLOPs
			}
			slices.Sort(tokens)
			n := len(tokens)
			fmt.Fprintf(&co, "| %s | %s | %d | %s | %d | %.1f | %d | %d | %.2f |\n", c.reranker, label, c.k, d, n,
				float64(sum)/float64(n), nearestRank(tokens, 50), nearestRank(tokens, 99), float64(flops)/float64(n)/1e9)
		}
	}

	for _, t := range []struct{ name, table string }{
		{"multifield", mf.String()}, {"rerank-beir", be.String()}, {"rerank-hybrid", hy.String()},
		{"rerank-gain", ga.String()}, {"rerank-expected", ex.String()}, {"rerank-cost", co.String()},
	} {
		if text, err = splice(text, t.name, t.table); err != nil {
			return "", err
		}
	}
	return text, nil
}

// readBGE reads the per-query nDCG@10 of the study's step 5 in path.
func readBGE(path string) (stage, error) {
	rows, err := readTSV(path, "qid\tndcg_cut_10\trecall_100\tunjudged_10\tfound_10\tof_10\tfound_100\tof_100")
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	s := make(stage, len(rows))
	for _, f := range rows {
		v, err := strconv.ParseFloat(f[1], 64)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if _, ok := s[f[0]]; ok {
			return nil, fmt.Errorf("%s: query %s twice", path, f[0])
		}
		s[f[0]] = eval.StageQuery{QID: f[0], NDCG10: v}
	}
	return s, nil
}
