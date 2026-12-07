package eval

import (
	"bufio"
	"fmt"
	"io"
	"maps"
	"slices"
	"strconv"
	"strings"
)

// RecallDepths are the depths of a first stage's recall that stand beside
// its reranked runs (SPEC §4, Reranking, item 8).
var RecallDepths = [4]int{10, 20, 50, 100}

// StageQuery is one query's measures of a first stage or a reranked run:
// nDCG@10 and Recall at RecallDepths, and for a reranked run the tokens and
// model FLOPs of its candidates (SPEC §4, Reranking, item 10), 0 for a first
// stage.
type StageQuery struct {
	QID           string
	NDCG10        float64
	Recall        [4]float64
	Tokens, FLOPs int64
}

// StageQueries measures every query of qrels on run, in query ID order;
// cost gives a query's tokens and FLOPs, or is nil for a first stage.
func StageQueries(qrels Qrels, run Run, cost func(qid string) (tokens, flops int64)) []StageQuery {
	out := make([]StageQuery, 0, len(qrels))
	for _, qid := range slices.Sorted(maps.Keys(qrels)) {
		judged, ranked := qrels[qid], Ranked(run[qid])
		q := StageQuery{QID: qid, NDCG10: NDCG(judged, ranked, 10)}
		for i, k := range RecallDepths {
			q.Recall[i] = Recall(judged, ranked, k)
		}
		if cost != nil {
			q.Tokens, q.FLOPs = cost(qid)
		}
		out = append(out, q)
	}
	return out
}

const stageHeader = "qid\tndcg_cut_10\trecall_10\trecall_20\trecall_50\trecall_100\ttokens\tflops"

// WriteStageQueries writes the measures as tab-separated lines under a
// header, the real numbers in full.
func WriteStageQueries(w io.Writer, qs []StageQuery) error {
	if _, err := fmt.Fprintln(w, stageHeader); err != nil {
		return err
	}
	f := func(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }
	for _, q := range qs {
		if _, err := fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\t%d\t%d\n", q.QID, f(q.NDCG10),
			f(q.Recall[0]), f(q.Recall[1]), f(q.Recall[2]), f(q.Recall[3]), q.Tokens, q.FLOPs); err != nil {
			return err
		}
	}
	return nil
}

// ReadStageQueries reads what WriteStageQueries writes.
func ReadStageQueries(r io.Reader) ([]StageQuery, error) {
	sc := bufio.NewScanner(r)
	if !sc.Scan() || sc.Text() != stageHeader {
		return nil, fmt.Errorf("stage measures: header is not %q", stageHeader)
	}
	var out []StageQuery
	for line := 2; sc.Scan(); line++ {
		f := strings.Split(sc.Text(), "\t")
		if len(f) != 8 {
			return nil, fmt.Errorf("stage measures line %d: %d fields, want 8", line, len(f))
		}
		q := StageQuery{QID: f[0]}
		var err error
		for i, p := range []*float64{&q.NDCG10, &q.Recall[0], &q.Recall[1], &q.Recall[2], &q.Recall[3]} {
			if *p, err = strconv.ParseFloat(f[1+i], 64); err != nil {
				return nil, fmt.Errorf("stage measures line %d: %w", line, err)
			}
		}
		for i, p := range []*int64{&q.Tokens, &q.FLOPs} {
			if *p, err = strconv.ParseInt(f[6+i], 10, 64); err != nil {
				return nil, fmt.Errorf("stage measures line %d: %w", line, err)
			}
		}
		out = append(out, q)
	}
	return out, sc.Err()
}
