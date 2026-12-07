package eval

import (
	"bytes"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

// stageFixture: q1 judges a (1) and b (2); its run ranks a first and b
// 15th. q2 judges c and has no hit. q3 is not judged and is left out.
func stageFixture() (Qrels, Run) {
	qrels := Qrels{"q1": {"a": 1, "b": 2}, "q2": {"c": 1}}
	run := Run{"q1": {{DocID: "a", Score: 100}}, "q3": {{DocID: "a", Score: 1}}}
	for i := range 13 {
		run["q1"] = append(run["q1"], Hit{DocID: fmt.Sprintf("x%02d", i), Score: float64(99 - i)})
	}
	run["q1"] = append(run["q1"], Hit{DocID: "b", Score: 50})
	return qrels, run
}

func TestStageQueries(t *testing.T) {
	qrels, run := stageFixture()
	cost := func(qid string) (int64, int64) { return int64(len(qid)) * 7, 9 }
	got := StageQueries(qrels, run, cost)
	// DCG@10 = 1 / log2(2); the ideal is 2 / log2(2) + 1 / log2(3).
	want := []StageQuery{
		{QID: "q1", NDCG10: 1 / (2 + 1/math.Log2(3)), Recall: [4]float64{0.5, 1, 1, 1}, Tokens: 14, FLOPs: 9},
		{QID: "q2", Tokens: 14, FLOPs: 9},
	}
	if len(got) != len(want) {
		t.Fatalf("%d queries, want %d", len(got), len(want))
	}
	for i := range want {
		g, w := got[i], want[i]
		if g.QID != w.QID || math.Abs(g.NDCG10-w.NDCG10) > 1e-12 || g.Recall != w.Recall || g.Tokens != w.Tokens || g.FLOPs != w.FLOPs {
			t.Errorf("query %d = %+v, want %+v", i, g, w)
		}
	}
	if first := StageQueries(qrels, run, nil); first[0].Tokens != 0 || first[0].FLOPs != 0 {
		t.Errorf("a first stage has cost %d, %d", first[0].Tokens, first[0].FLOPs)
	}
}

func TestStageQueriesRoundTrip(t *testing.T) {
	qrels, run := stageFixture()
	qs := StageQueries(qrels, run, func(string) (int64, int64) { return 123456789, 987654321987 })
	var b bytes.Buffer
	if err := WriteStageQueries(&b, qs); err != nil {
		t.Fatal(err)
	}
	got, err := ReadStageQueries(bytes.NewReader(b.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, qs) {
		t.Errorf("read back %+v, want %+v", got, qs)
	}
	broken := strings.Replace(b.String(), "recall_10\t", "recall_100\t", 1)
	if _, err := ReadStageQueries(strings.NewReader(broken)); err == nil {
		t.Error("a file with another header is read")
	}
}
