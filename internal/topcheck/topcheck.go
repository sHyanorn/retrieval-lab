// Package topcheck checks a comparator's exact search against this system's
// (D027, D060): query by query, the comparator's first 10 documents must be
// the reference's first 10 in the same order, except where two documents
// tie. Two documents tie when the reference gives them the same score, when
// the comparator gives them the same score, or, with a tolerance of n ulps,
// when the reference's two scores, rounded to float32, lie at most n float32
// steps apart.
package topcheck

import (
	"math"
	"slices"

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
	Listed   []Query `json:"listed"`
}

// Passed reports whether no query differs.
func (r Result) Passed() bool { return r.Differs == 0 }

// Check compares got with ref for every query of ref, each query's hits in
// the order the run files list them, best first. The reference must list
// enough documents per query to score the comparator's top 10; a
// comparator's document the reference does not list can only match by the
// comparator's own tie.
func Check(ref, got eval.Run, ulps int) Result {
	res := Result{ULPLimit: ulps}
	qids := make([]string, 0, len(ref))
	for q := range ref {
		qids = append(qids, q)
	}
	slices.Sort(qids)
	for _, q := range qids {
		out := query(q, ref[q], got[q], ulps)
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
	return res
}

func query(qid string, ref, got []eval.Hit, ulps int) Query {
	refScore := map[string]float64{}
	for _, h := range ref {
		refScore[h.DocID] = h.Score
	}
	gotScore := map[string]float64{}
	for _, h := range got {
		gotScore[h.DocID] = h.Score
	}
	out := Query{QID: qid, Outcome: "equal"}
	for i := range min(K, len(ref)) {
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
		case inRef && ulps > 0 && steps(gs, rs) <= ulps:
			out.Outcome = "ulps"
		default:
			return Query{QID: qid, Outcome: "differs", Rank: i + 1, Reference: r, Got: g}
		}
	}
	// Excused rank by rank, swaps could chain a document out of the top 10:
	// each of the reference's first 10 that the comparator's lacks must tie
	// with the comparator's last.
	n := min(K, len(ref))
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
		case lastInRef && ulps > 0 && steps(ls, h.Score) <= ulps:
			out.Outcome = "ulps"
		default:
			return Query{QID: qid, Outcome: "differs", Rank: i + 1, Reference: h.DocID, Got: last.DocID}
		}
	}
	return out
}

// steps is the number of float32 values from a to b, each rounded to
// float32.
func steps(a, b float64) int {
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
