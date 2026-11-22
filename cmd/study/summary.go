package main

import (
	"fmt"
	"math"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/study"
)

// symbols is the key to the tables, in the words of Section 3.
const symbols = `## Reading the tables

| Symbol | Meaning |
| --- | --- |
| L, L̄ | the loss: nDCG@10 under exact search minus that under HNSW, averaged over the queries and the builds of seeds 1 to 4; L̄ is its mean over datasets |
| Ē | the difference of two models' L̄, the first minus the second; in the H3 table, of their mean nDCG@10 |
| R̄ | the range of L̄ over the models; the tables give the upper end of its 90% interval |
| δ | 0.005, below which a change counts as negligible; 0.0025 and 0.01 in the exploratory columns |
| S_r | the datasets where every confirmatory model is matched to neighbour recall r: each of its four builds reaches r and is at most 0.01 above it |
| label | apart: a pair is rejected and \|Ē\| exceeds δ; equivalent: not apart and the upper end of R̄ is below δ; unresolved: neither |
| τ-b | Kendall's τ-b between the models' orders under exact search and under HNSW |
| L_D, L_F, φ | the loss of the dense and of the fused run, summed over the models and averaged over the datasets; φ = 1 - L_F / L_D |
| † | not matched at recall 0.95 |
| n/a | not defined: H2 and H3 are read only at the recall targets, not at the points ef 10 and ef 40; the reading before it does not apply; or fewer than three datasets or two models are matched |
| not run | the build or run does not exist |
| none | nothing to list: no model is unmatched, or no dataset is in S_r |
`

// summary states each hypothesis's verdict with its numbers, from the
// same results as the tables.
func (rp *reporter) summary(h1 *study.Comparison, at95 opResult, h4 study.H4Result, h5 study.H5Result) string {
	s := rp.s
	var b strings.Builder
	b.WriteString("## Summary\n\n")
	fmt.Fprintf(&b, "Confirmatory models (%d): %s. Confirmatory datasets (%d): %s.", len(s.cmodels), strings.Join(s.cmodels, ", "),
		len(s.cdatasets), strings.Join(s.cdatasets, ", "))
	if len(s.failed) > 0 {
		fmt.Fprintf(&b, " Left out by a failed check of Section 5: %s.", strings.Join(s.failed, ", "))
	}
	b.WriteString("\n\n")

	lo, hi := span(h1.Means)
	b.WriteString("- " + fmt.Sprintf("H1, at ef 40 over %d datasets: %s. The models' averaged losses run from %s to %s, and the test rejects %s pairs, %d of them with |Ē| above δ.",
		len(s.cdatasets), study.H1(h1.Label(study.Delta)), f4(lo), f4(hi), rejected(h1.Pairs), apartPairs(h1.Pairs)) + "\n")

	b.WriteString("- ")
	if h2 := at95.h2; h2.Verdict == study.NotTestable {
		fmt.Fprintf(&b, "H2, at recall 0.95: not testable, S_0.95 holds %d datasets, fewer than three.", len(at95.datasets))
	} else {
		lo, hi = span(at95.cmp.Means)
		fmt.Fprintf(&b, "H2, at recall 0.95 over the %d datasets of S_0.95: %s. The test rejects %s pairs, the upper end of R̄'s 90%% interval is %s, and the models' averaged losses run from %s to %s.",
			len(at95.datasets), h2.Verdict, rejected(at95.cmp.Pairs), f4(at95.cmp.RangeBound), f4(lo), f4(hi))
		if h2.Verdict == study.Supported {
			b.WriteString(" " + summaryReadings[h2.Reading] + ".")
			if h2.Negligible {
				b.WriteString(" Every model's loss is negligible, and nothing more is read.")
			}
		}
	}
	b.WriteString("\n- ")
	if h3 := at95.h3; h3.Verdict == study.NotTestable {
		b.WriteString("H3: not testable, as for H2.")
	} else {
		fmt.Fprintf(&b, "H3, on the same datasets: %s. Exact search orders %d of %d pairs; of those, HNSW reverses %d and leaves %d unordered. τ-b between the two orders is %s.",
			h3.Verdict, h3.Ordered, len(h3.Exact), h3.Reversed, h3.Unordered, f2(h3.Tau))
	}
	b.WriteString("\n- ")
	if h4.Verdict == study.NotTestable {
		b.WriteString("H4: not testable, the cells with seed 1 matched cover fewer than three datasets.")
	} else {
		n, n40 := atLeast(h4.Ranges, study.Delta), atLeast(h4.Ranges40, study.Delta)
		fmt.Fprintf(&b, "H4, at the recall 0.95 setting: %s. In %d of %d cells with seed 1 matched, the mean nDCG@10 of the four builds spans δ or more at seed 1's ef, by up to %s; at ef 40 it does in %d of %d, by up to %s. The range of four builds understates the spread of all possible builds.",
			h4.Verdict, n, len(h4.Cells), f4(maxOf(h4.Ranges)), n40, len(h4.Cells), f4(maxOf(h4.Ranges40)))
	}
	b.WriteString("\n- ")
	fmt.Fprintf(&b, "H5, fusion with BM25 by RRF at ef 100: %s. L_D is %s and L_F %s, so φ is %s with a 95%% interval of %s to %s, %s.\n",
		h5.Verdict, f4(h5.LD), f4(h5.LF), f2(h5.Phi), f2(h5.PhiLo), f2(h5.PhiHi), h5Position(h5))
	b.WriteString("\n" + symbols)
	return b.String()
}

// summaryReadings are the readings of a supported H2 with the conditions
// Section 3 gives them.
var summaryReadings = map[study.Reading]string{
	study.ReadingRemoved:    "H1's label over S_0.95 is apart and some L̄ lies outside (−δ, δ): on these datasets the dependence on the model at equal ef does not survive matching the models on neighbour recall, at the resolution δ",
	study.ReadingSideBySide: "H1's label over S_0.95 is apart and every L̄ lies inside (−δ, δ): two facts side by side, the losses differ at ef = 40, and at recall 0.95 none reaches δ in size",
	study.ReadingNeither:    "H1's label over S_0.95 is equivalent: the loss does not depend on the model at either operating point, at the resolution δ",
	study.ReadingAt95Only:   "H1's label over S_0.95 is unresolved: at recall 0.95 the losses agree within δ; at ef = 40 a dependence is neither shown nor excluded",
}

// h5Position says where the interval of φ lies against 0.5, H5's threshold.
func h5Position(r study.H5Result) string {
	switch {
	case r.Verdict == study.NotTestable:
		return "and the 95% interval of L_D reaches zero"
	case r.PhiLo > 0.5:
		return "above the 0.5 that H5 sets"
	case r.PhiHi < 0.5:
		return "below the 0.5 that H5 sets"
	}
	return "which contains the 0.5 that H5 sets"
}

func span(v []float64) (lo, hi float64) {
	lo, hi = math.Inf(1), math.Inf(-1)
	for _, x := range v {
		lo, hi = min(lo, x), max(hi, x)
	}
	return lo, hi
}

func maxOf(v []float64) float64 {
	_, hi := span(v)
	return hi
}

func atLeast(v []float64, x float64) int {
	n := 0
	for _, y := range v {
		if y >= x {
			n++
		}
	}
	return n
}

// apartPairs counts the pairs the test rejects with |Ē| above δ.
func apartPairs(ps []study.Pair) int {
	n := 0
	for _, p := range ps {
		if p.Reject && math.Abs(p.Diff) > study.Delta {
			n++
		}
	}
	return n
}
