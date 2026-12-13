// Package topcheck checks a comparator's exact search against this system's
// (D027, D060): query by query, the comparator's first 10 documents must be
// the reference's first 10 in the same order, except where two documents
// tie. CheckDepth applies the same rule to a deeper list, and Hybrid checks
// Qdrant's hybrid search in two parts (D061). Two documents tie when the reference gives them the same score, when
// the comparator gives them the same score, or, with a tolerance of n ulps,
// when the reference's two scores, rounded to float32, lie at most n float32
// steps apart.
package topcheck

import (
	"cmp"
	"maps"
	"math"
	"math/big"
	"slices"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// K is the depth checked.
const K = 10

// Query is the outcome of one query.
type Query struct {
	QID string `json:"qid"`
	// How the comparator's top 10 matched: "equal", "tie" (a swap within
	// equal scores), "ulps" (a swap the tolerance excuses) or "differs".
	Outcome string `json:"outcome"`
	// For "differs", the first rank, from 1, that no rule excuses, and the
	// two documents there, the comparator's empty where it has fewer hits.
	Rank      int    `json:"rank,omitempty"`
	Reference string `json:"reference,omitempty"`
	Got       string `json:"got,omitempty"`
}

// Result counts the outcomes over the reference's queries and lists every
// query that was not equal.
type Result struct {
	Queries  int     `json:"queries"`
	Equal    int     `json:"equal"`
	Tie      int     `json:"tie"`
	ULPs     int     `json:"ulps"`
	Differs  int     `json:"differs"`
	ULPLimit int     `json:"ulp_limit"`
	Depth    int     `json:"depth"`
	Listed   []Query `json:"listed"`
}

// Passed reports whether no query differs.
func (r Result) Passed() bool { return r.Differs == 0 }

// Check compares got with ref for every query of ref, each query's hits in
// the order the run files list them, best first. The reference must list
// enough documents per query to score the comparator's top 10; a
// comparator's document the reference does not list can only match by the
// comparator's own tie.
func Check(ref, got eval.Run, ulps int) Result { return CheckDepth(ref, got, ulps, K) }

// CheckDepth is Check over the first depth documents in place of the first
// 10.
func CheckDepth(ref, got eval.Run, ulps, depth int) Result {
	res := Result{ULPLimit: ulps, Depth: depth}
	qids := make([]string, 0, len(ref))
	for q := range ref {
		qids = append(qids, q)
	}
	slices.Sort(qids)
	for _, q := range qids {
		out := query(q, ref[q], got[q], ulps, depth)
		res.Queries++
		switch out.Outcome {
		case "equal":
			res.Equal++
		case "tie":
			res.Tie++
		case "ulps":
			res.ULPs++
		default:
			res.Differs++
		}
		if out.Outcome != "equal" {
			res.Listed = append(res.Listed, out)
		}
	}
	// A query the comparator answers and the reference lacks differs.
	for _, q := range slices.Sorted(maps.Keys(got)) {
		if _, ok := ref[q]; !ok && len(got[q]) > 0 {
			res.Queries++
			res.Differs++
			res.Listed = append(res.Listed, Query{QID: q, Outcome: "differs", Rank: 1, Got: got[q][0].DocID})
		}
	}
	return res
}

func query(qid string, ref, got []eval.Hit, ulps, depth int) Query {
	refScore := map[string]float64{}
	for _, h := range ref {
		refScore[h.DocID] = h.Score
	}
	gotScore := map[string]float64{}
	for _, h := range got {
		gotScore[h.DocID] = h.Score
	}
	out := Query{QID: qid, Outcome: "equal"}
	for i := range min(depth, len(ref)) {
		r := ref[i].DocID
		if i >= len(got) {
			return Query{QID: qid, Outcome: "differs", Rank: i + 1, Reference: r}
		}
		g := got[i].DocID
		if g == r {
			continue
		}
		rs := ref[i].Score
		gs, inRef := refScore[g]
		gr, rInGot := gotScore[r]
		switch {
		case inRef && gs == rs, rInGot && gr == got[i].Score:
			if out.Outcome == "equal" {
				out.Outcome = "tie"
			}
		case inRef && ulps > 0 && Steps(gs, rs) <= ulps:
			out.Outcome = "ulps"
		default:
			return Query{QID: qid, Outcome: "differs", Rank: i + 1, Reference: r, Got: g}
		}
	}
	// A reference shorter than depth lists every document it has, so a
	// comparator's document after it, within depth, differs.
	if len(ref) < depth && len(got) > len(ref) {
		return Query{QID: qid, Outcome: "differs", Rank: len(ref) + 1, Got: got[len(ref)].DocID}
	}
	// Excused rank by rank, swaps could chain a document out of the top
	// depth: each of the reference's first depth that the comparator's lacks
	// must tie with the comparator's last.
	n := min(depth, len(ref))
	if n == 0 {
		return out
	}
	kept := map[string]bool{}
	for _, h := range got[:n] {
		kept[h.DocID] = true
	}
	last := got[n-1]
	for i, h := range ref[:n] {
		if kept[h.DocID] {
			continue
		}
		ls, lastInRef := refScore[last.DocID]
		gs, inGot := gotScore[h.DocID]
		switch {
		case lastInRef && ls == h.Score, inGot && gs == last.Score:
			if out.Outcome == "equal" {
				out.Outcome = "tie"
			}
		case lastInRef && ulps > 0 && Steps(ls, h.Score) <= ulps:
			out.Outcome = "ulps"
		default:
			return Query{QID: qid, Outcome: "differs", Rank: i + 1, Reference: h.DocID, Got: last.DocID}
		}
	}
	return out
}

// Steps is the number of float32 values from a to b, each rounded to
// float32.
func Steps(a, b float64) int {
	d := ordered(float32(a)) - ordered(float32(b))
	if d < 0 {
		d = -d
	}
	if d > math.MaxInt32 {
		return math.MaxInt32
	}
	return int(d)
}

// ordered maps float32 values to integers in the same order, adjacent values
// to adjacent integers.
func ordered(f float32) int64 {
	b := int64(math.Float32bits(f))
	if b&(1<<31) != 0 {
		return -(b &^ (1 << 31))
	}
	return b
}

// RRFK is this system's RRF constant (D015), ranks counted from 1.
const RRFK = 60

// HybridResult is the check of a hybrid search in two parts (D061).
type HybridResult struct {
	// Fusion compares the comparator's hybrid top 10 with RRF computed here
	// from the comparator's own two lists, documents of equal fused score
	// allowed to swap.
	Fusion Result `json:"fusion"`
	// Sparse and Dense compare the comparator's two lists with this
	// system's, to their depths, swaps allowed only within ties.
	Sparse Result `json:"sparse"`
	Dense  Result `json:"dense"`
	Passed bool   `json:"passed"`
}

// Hybrid checks a comparator's exact hybrid search. hybrid is its fused top
// 10; sparse and dense are its two lists searched alone, best first, at
// least bm25Depth and denseDepth deep; refSparse and refDense are this
// system's BM25 run and exact dense run, deep enough to score the
// comparator's lists. The fusion is checked first: RRF with k RRFK over the
// comparator's lists, cut to the depths and taken in the comparator's
// order, must give its hybrid top 10, equal fused scores aside (a document
// at rank r of one list only scores the same as any other such document,
// and this system orders those by document ID where the comparator has its
// own order). Then each list must be this system's to its depth, ties
// aside, sparseULPs float32 steps of tolerance for the sparse list as in
// Check and none for the dense one. Both parts must pass.
func Hybrid(hybrid, sparse, dense, refSparse, refDense eval.Run, bm25Depth, denseDepth, sparseULPs int) HybridResult {
	fused := ExactRRF(sparse, dense, bm25Depth, denseDepth)
	r := HybridResult{
		Fusion: CheckDepth(fused, hybrid, 0, K),
		Sparse: CheckDepth(refSparse, sparse, sparseULPs, bm25Depth),
		Dense:  CheckDepth(refDense, dense, 0, denseDepth),
	}
	r.Passed = r.Fusion.Passed() && r.Sparse.Passed() && r.Dense.Passed()
	return r
}

// ExactRRF is RRF with k RRFK over the first aDepth hits of a and the first
// bDepth of b, as internal/fusion computes it, except that each document's
// score is summed as an exact fraction of the two ranks before it is
// rounded to float64: two documents whose sums are equal get equal scores,
// which float64 sums in either order need not give (1/231 + 1/63 against
// 2/99). Hits are ordered by the exact sum, then document ID.
func ExactRRF(a, b eval.Run, aDepth, bDepth int) eval.Run {
	sums := map[string]map[string]*big.Rat{}
	add := func(run eval.Run, depth int) {
		for q, hits := range run {
			if sums[q] == nil {
				sums[q] = map[string]*big.Rat{}
			}
			for i, h := range hits[:min(depth, len(hits))] {
				if sums[q][h.DocID] == nil {
					sums[q][h.DocID] = new(big.Rat)
				}
				sums[q][h.DocID].Add(sums[q][h.DocID], big.NewRat(1, int64(RRFK+i+1)))
			}
		}
	}
	add(a, aDepth)
	add(b, bDepth)
	out := eval.Run{}
	for q, docs := range sums {
		ids := slices.Collect(maps.Keys(docs))
		slices.SortFunc(ids, func(x, y string) int {
			return cmp.Or(docs[y].Cmp(docs[x]), strings.Compare(x, y))
		})
		hits := make([]eval.Hit, len(ids))
		for i, id := range ids {
			f, _ := docs[id].Float64()
			hits[i] = eval.Hit{DocID: id, Score: f}
		}
		out[q] = hits
	}
	return out
}
