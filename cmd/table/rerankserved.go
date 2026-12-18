package main

import (
	"fmt"
	"math"
	"path/filepath"
	"strings"
)

// rerankServedFiles are the inputs of -rerank-served: round M9's results
// (m9.json and the passes' summaries) and the per-query files of SPEC §4 that
// hold each reranked run's nDCG@10.
type rerankServedFiles struct {
	m9, perquery string
}

// m9File is what scripts/s4-m9.sh writes into m9.json.
type m9File struct {
	PriceReadAt string   `json:"price_read_at"`
	Passes      []m9Pass `json:"passes"`
}

type m9Pass struct {
	Name    string               `json:"name"`
	Model   string               `json:"model"`
	Queries int                  `json:"queries"`
	Check   bool                 `json:"check"`
	Depths  []map[string]float64 `json:"depths"`
}

// passSummary is the part of <pass>.json that the tables read: the nDCG@10
// of the committed per-query files over the pass's queries, as its check
// computed it.
type passSummary struct {
	Check struct {
		Passes bool `json:"passes"`
		Depths []struct {
			K         int     `json:"k"`
			Committed float64 `json:"ndcg10_committed"`
		} `json:"depths"`
	} `json:"check"`
}

var m9Rerankers = map[string]struct{ label, file string }{
	"cross-encoder/ms-marco-MiniLM-L6-v2":      {"MiniLM", "minilm"},
	"Alibaba-NLP/gte-reranker-modernbert-base": {"gte", "gte"},
}

// m9Depth is one depth of one pass.
type m9Depth struct {
	reranker, file string
	k              int
	f              map[string]float64
}

// cheapest is the type of the depth's second dollar figure and its value:
// the cheapest type whose memory holds the pass, which is cpu3g itself when
// m9.json gives no other.
func (d m9Depth) cheapest() (string, float64) {
	for key, v := range d.f {
		if t, ok := strings.CutPrefix(key, "usd_per_1000_"); ok && t != "cpu3g" {
			return t, v
		}
	}
	return "cpu3g", d.f["usd_per_1000_cpu3g"]
}

// rerankServedTables writes the three tables of BENCHMARKS.md, Reranking
// served, Results, from round M9's files and the per-query files.
func rerankServedTables(text string, f rerankServedFiles) (string, error) {
	var m9 m9File
	if err := readJSON(filepath.Join(f.m9, "m9.json"), &m9); err != nil {
		return "", err
	}
	if m9.PriceReadAt == "" {
		return "", fmt.Errorf("%s: no price_read_at", f.m9)
	}
	passes := map[string][]m9Depth{}
	for _, p := range m9.Passes {
		r, ok := m9Rerankers[p.Model]
		if !ok {
			return "", fmt.Errorf("pass %s: reranker %q", p.Name, p.Model)
		}
		if !p.Check {
			return "", fmt.Errorf("pass %s did not pass its check", p.Name)
		}
		for _, d := range p.Depths {
			passes[p.Name] = append(passes[p.Name], m9Depth{r.label, r.file, int(d["k"]), d})
		}
	}
	for _, n := range []string{"minilm-all", "gte-all", "minilm-one", "gte-one"} {
		if len(passes[n]) == 0 {
			return "", fmt.Errorf("%s: no pass %s", f.m9, n)
		}
	}
	loaded := append(append([]m9Depth{}, passes["minilm-all"]...), passes["gte-all"]...)
	alone := append(append([]m9Depth{}, passes["minilm-one"]...), passes["gte-one"]...)
	key := func(d m9Depth) string { return fmt.Sprintf("%s-k%d", d.file, d.k) }
	allTokens, oneMean := map[string]float64{}, map[string]float64{}
	for _, d := range loaded {
		allTokens[key(d)] = d.f["tokens_mean"]
	}
	for _, d := range alone {
		oneMean[key(d)] = d.f["mean_s"]
	}

	var lt strings.Builder
	lt.WriteString("| Reranker | k | Tokens per query, mean | Seconds per query, mean | p50 | p99 | Queries per second on 8 vCPUs | USD per 1,000 queries, cpu3g | USD per 1,000 queries, cheapest type |\n|---|---|---|---|---|---|---|---|---|\n")
	cheapType := ""
	for _, d := range loaded {
		t, usd := d.cheapest()
		if cheapType != "" && t != cheapType {
			return "", fmt.Errorf("the cheapest type is %s for one pass and %s for another", cheapType, t)
		}
		cheapType = t
		fmt.Fprintf(&lt, "| %s | %d | %.1f | %.3f | %.3f | %.3f | %.2f | %.4f | %.4f (%s) |\n", d.reranker, d.k, d.f["tokens_mean"],
			d.f["mean_s"], d.f["p50_s"], d.f["p99_s"], d.f["queries_per_s"], d.f["usd_per_1000_cpu3g"], usd, t)
	}

	var ot strings.Builder
	ot.WriteString("| Reranker | k | Tokens per query, mean, these 500 | all 3,452 | Seconds per query, mean | p50 | p99 |\n|---|---|---|---|---|---|---|\n")
	for _, d := range alone {
		all, ok := allTokens[key(d)]
		if !ok {
			return "", fmt.Errorf("%s at k %d: no loaded pass", d.reranker, d.k)
		}
		fmt.Fprintf(&ot, "| %s | %d | %.1f | %.1f | %.3f | %.3f | %.3f |\n", d.reranker, d.k, d.f["tokens_mean"], all, d.f["mean_s"], d.f["p50_s"], d.f["p99_s"])
	}

	// The nDCG@10 of each reranked run over all its queries, from its
	// per-query file, held to the value the loaded pass's check computed.
	sums, err := readManifests(f.perquery)
	if err != nil {
		return "", err
	}
	committed := map[string]float64{}
	for _, n := range []string{"minilm-all", "gte-all"} {
		var s passSummary
		if err := readJSON(filepath.Join(f.m9, n+".json"), &s); err != nil {
			return "", err
		}
		if !s.Check.Passes {
			return "", fmt.Errorf("%s.json: the check did not pass", n)
		}
		file := strings.TrimSuffix(n, "-all")
		for _, c := range s.Check.Depths {
			committed[fmt.Sprintf("%s-k%d", file, c.K)] = c.Committed
		}
	}
	var vt strings.Builder
	fmt.Fprintf(&vt, "| Reranker | k | nDCG@10 | Seconds per query alone, mean | USD per 1,000 queries, cpu3g | USD per 1,000 queries, %s |\n|---|---|---|---|---|---|\n", cheapType)
	for _, d := range loaded {
		st, err := readStage(f.perquery, "nq.hybrid."+key(d), sums)
		if err != nil {
			return "", err
		}
		if st == nil {
			return "", fmt.Errorf("%s: no nq.hybrid.%s.tsv", f.perquery, key(d))
		}
		n := st.mean(ndcg)
		if c, ok := committed[key(d)]; !ok || math.Abs(n-c) > 1e-9 {
			return "", fmt.Errorf("nq.hybrid.%s.tsv: nDCG@10 %.6f, its pass's check read %.6f", key(d), n, c)
		}
		alone, ok := oneMean[key(d)]
		if !ok {
			return "", fmt.Errorf("%s at k %d: no pass on one vCPU", d.reranker, d.k)
		}
		_, usd := d.cheapest()
		fmt.Fprintf(&vt, "| %s | %d | %.4f | %.3f | %.4f | %.4f |\n", d.reranker, d.k, n, alone, d.f["usd_per_1000_cpu3g"], usd)
	}

	for _, t := range []struct{ name, table string }{
		{"rerank-served-loaded", lt.String()},
		{"rerank-served-one", ot.String()},
		{"rerank-served-value", vt.String()},
	} {
		if text, err = splice(text, t.name, t.table); err != nil {
			return "", err
		}
	}
	return text, nil
}
