package main

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/fusion"
)

func TestReadQueryVectors(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "queries")
	if err := dense.WriteFaissFlat(dir, []string{"q2", "q1", "q9"}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3); err != nil {
		t.Fatal(err)
	}
	got, err := readQueryVectors(dir, []string{"q1", "q2"}, 3)
	if err != nil || len(got) != 2 || !slices.Equal(got["q1"], []float32{4, 5, 6}) || !slices.Equal(got["q2"], []float32{1, 2, 3}) {
		t.Fatalf("readQueryVectors = %v, %v", got, err)
	}
	if _, err := readQueryVectors(dir, []string{"q1", "q3"}, 3); err == nil {
		t.Error("a test query without a vector was accepted")
	}
	if _, err := readQueryVectors(dir, []string{"q1"}, 4); err == nil {
		t.Error("query vectors of another dimension than the documents' were accepted")
	}
}

func TestWriteQueryVectorsReadsBack(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "queries")
	qids := []string{"q1", "q2"}
	byQID := map[string][]float32{"q1": {1, -0.5}, "q2": {float32(math.Pi), 1e-30}}
	if err := writeQueryVectors(dir, qids, byQID, 2); err != nil {
		t.Fatal(err)
	}
	got, err := readQueryVectors(dir, qids, 2)
	if err != nil || len(got) != 2 || !slices.Equal(got["q1"], byQID["q1"]) || !slices.Equal(got["q2"], byQID["q2"]) {
		t.Fatalf("readQueryVectors = %v, %v; wrote %v", got, err, byQID)
	}
}

// TestStudyRunCutsTiesAsTrecEval searches 40 documents on the unit circle,
// at decreasing cosine to the query, on a graph that finds them all at ef
// 40. The 10th and 11th are the same vector: node 2, a, and node 39, z. The
// graph keeps the lower node, a; trec_eval ranks z 10th in the exact run.
func TestStudyRunCutsTiesAsTrecEval(t *testing.T) {
	const n, ef = 40, 40
	x := &dense.Index{IDs: make([]string, n), Vecs: make([]float32, 2*n)}
	rank := 0
	for i := range n {
		id, r := fmt.Sprintf("d%02d", i), 9
		switch i {
		case 2:
			id = "a"
		case n - 1:
			id = "z"
		default:
			if rank == 9 {
				rank++
			}
			r = rank
			rank++
		}
		theta := 0.03 * float64(r)
		x.IDs[i] = id
		x.Vecs[2*i], x.Vecs[2*i+1] = float32(math.Cos(theta)), float32(math.Sin(theta))
	}
	q := map[string][]float32{"q": {1, 0}}
	qrels := eval.Qrels{"q": {"d00": 1, "z": 1}}

	var b bytes.Buffer
	search := func(qid string, k int) ([]eval.Hit, error) { return x.Search(q[qid], k), nil }
	if _, err := eval.RunQueries(&b, search, map[string]string{"q": "q"}, 1000, "t"); err != nil {
		t.Fatal(err)
	}
	exact, err := eval.ReadRun(&b)
	if err != nil {
		t.Fatal(err)
	}
	want := eval.PerQuery(qrels, exact, exact)[0]

	measure := func(study bool) eval.Query {
		prefix := filepath.Join(t.TempDir(), "hnsw")
		if _, err := approximate(x, q, 1000, prefix, "t", graph{seed: 0, m: 16, efc: 200, efs: []int{ef}, study: study, code: dense.Float32}, false); err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(fmt.Sprintf("%s-ef%d.run", prefix, ef))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close() //nolint:errcheck // read only
		run, err := eval.ReadRun(f)
		if err != nil {
			t.Fatal(err)
		}
		if len(run["q"]) != dense.GraphDepth(ef) {
			t.Errorf("run of %d hits, want %d", len(run["q"]), dense.GraphDepth(ef))
		}
		return eval.PerQuery(qrels, run, exact)[0]
	}
	if got := measure(true); got.NDCG10 != want.NDCG10 || got.Found10 != 10 || got.Of10 != 10 {
		t.Errorf("study run: nDCG@10 %v (exact %v), neighbour recall %d of %d, want no loss", got.NDCG10, want.NDCG10, got.Found10, got.Of10)
	}
	// M3's run keeps the graph's choice, a, and loses z's gain.
	if got := measure(false); got.NDCG10 == want.NDCG10 {
		t.Error("the run cut by the graph's order of nodes passed")
	}
}

func TestCutRanksPrintedScores(t *testing.T) {
	// a and z differ in the seventh decimal and print alike: trec_eval reads
	// a tie and ranks z first.
	hits := []eval.Hit{{DocID: "b", Score: 0.9}, {DocID: "a", Score: 0.5000004}, {DocID: "z", Score: 0.5000001}, {DocID: "c", Score: 0.1}}
	if eval.Ranked(hits)[1].DocID != "a" {
		t.Fatal("a is not above z in the raw scores")
	}
	got := cut(hits, 2)
	if len(got) != 2 || got[0].DocID != "b" || got[1].DocID != "z" {
		t.Errorf("cut = %v, want b then z", got)
	}
}

// TestWorkersWriteTheSameRun writes the exact run of a small dataset with
// one worker and with four, and wants the same file. Some documents share a
// vector, so that ties are ordered by ID, and some queries are documents, so
// that the self-hit is removed.
func TestWorkersWriteTheSameRun(t *testing.T) {
	const n, nq, dim = 300, 40, 4
	dir := t.TempDir()
	data := filepath.Join(dir, "data")
	if err := os.MkdirAll(filepath.Join(data, "qrels"), 0o755); err != nil {
		t.Fatal(err)
	}
	ids, vecs := make([]string, n), make([]float32, n*dim)
	for i := range n {
		ids[i] = fmt.Sprintf("d%03d", i)
		for j := range dim {
			vecs[i*dim+j] = float32(math.Sin(float64((i%97 + 1) * (j + 3)))) // i and i+97 share a vector
		}
	}
	qids, qvecs := make([]string, nq), make([]float32, nq*dim)
	qrels := "query-id\tcorpus-id\tscore\n"
	for i := range nq {
		qids[i] = fmt.Sprintf("q%02d", i)
		if i%5 == 0 {
			qids[i] = ids[i*7]
		}
		copy(qvecs[i*dim:], vecs[(i*7)*dim:(i*7+1)*dim])
		qrels += fmt.Sprintf("%s\t%s\t1\n", qids[i], ids[(i*11+1)%n]) // never the query's own document
	}
	if err := os.WriteFile(filepath.Join(data, "qrels", "test.tsv"), []byte(qrels), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := dense.WriteFaissFlat(filepath.Join(dir, "docs"), ids, vecs, dim); err != nil {
		t.Fatal(err)
	}
	if err := dense.WriteFaissFlat(filepath.Join(dir, "queries"), qids, qvecs, dim); err != nil {
		t.Fatal(err)
	}
	write := func(workers int) []byte {
		out := filepath.Join(dir, fmt.Sprintf("w%d.run", workers))
		if err := run(data, filepath.Join(dir, "docs"), filepath.Join(dir, "queries"), "", "", "", out, "t", 100, "", graph{workers: workers}, io.Discard); err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	one, four := write(1), write(4)
	if len(one) == 0 || !bytes.Equal(one, four) {
		t.Fatalf("runs differ: %d bytes with one worker, %d with four", len(one), len(four))
	}
	if bytes.Contains(one, []byte("d000 Q0 d000")) || !bytes.Contains(one, []byte("\nd035 Q0 d132 1 ")) {
		t.Fatalf("self-hit kept, or tie not first by ID:\n%.400s", one)
	}
}

// An HNSW run that holds every document of the exact run, or of its top at
// the dense run's depth, must fuse to the same run (PREREGISTRATION.md,
// Section 6). It does once fusion ranks each dense run as trec_eval does;
// by their lines the two differ, since the exact run lists ties by
// document ID ascending and the study's HNSW runs by ID descending.
func TestFusedRunsOfTheSameDocumentsAgree(t *testing.T) {
	file := func(h []eval.Hit) eval.Run {
		var b bytes.Buffer
		if err := eval.WriteRun(&b, "q", h, "t"); err != nil {
			t.Fatal(err)
		}
		r, err := eval.ReadRun(&b)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	bm25 := eval.Run{"q": {{DocID: "c", Score: 3}}}
	fuse := func(d eval.Run, depth int) []eval.Hit {
		return fusion.RRF([]eval.Run{bm25, d}, []int{1000, depth}, 60, 1000)["q"]
	}
	for _, c := range []struct {
		name  string
		ids   []string
		vecs  []float32
		depth int
	}{
		// a and z tie at 1, above c.
		{"tie above the depth", []string{"a", "z", "c"}, []float32{1, 0, 1, 0, 0, 1}, 100},
		// x and y tie at 0.8 across a depth of 2: the exact run's first two
		// lines hold x, trec_eval's top two y.
		{"tie across the depth", []string{"b", "x", "y"}, []float32{1, 0, 0.6, 0.8, 0.6, 0.8}, 2},
	} {
		x := &dense.Index{IDs: c.ids, Vecs: c.vecs}
		hits := x.Search([]float32{1, 0}, 1000)
		exact := file(hits)                // as cmd/dense writes the exact run
		approx := file(cut(hits, c.depth)) // as cmd/dense -grid study writes a run that found them all
		if e, a := fuse(fusion.TrecOrder(exact), c.depth), fuse(fusion.TrecOrder(approx), c.depth); !slices.Equal(e, a) {
			t.Errorf("%s: fused %v with the exact run, %v with an HNSW run of the same documents", c.name, e, a)
		}
		if e, a := fuse(exact, c.depth), fuse(approx, c.depth); slices.Equal(e, a) {
			t.Errorf("%s: by their lines the two runs fuse alike, %v", c.name, e)
		}
	}
}

// TestGridAllEqualsExact runs the grid all with int8 and binary on rows
// whose inner products tie exactly, with one query whose ID is a document's:
// each run equals the exact run byte for byte, on a graph strongly connected
// on layer 0 (SPEC §7, criterion 3).
func TestGridAllEqualsExact(t *testing.T) {
	const n, dim = 300, 16
	r := rand.New(rand.NewPCG(11, 11))
	x := &dense.Index{}
	for i := range n {
		for range dim {
			x.Vecs = append(x.Vecs, float32(r.IntN(9)-4)/16)
		}
		x.IDs = append(x.IDs, fmt.Sprintf("d%03d", n-1-i))
	}
	q := map[string][]float32{}
	for i := range 12 {
		v := make([]float32, dim)
		for j := range v {
			v[j] = float32(r.IntN(9)-4) / 16
		}
		q[fmt.Sprintf("q%02d", i)] = v
	}
	q["d299"] = slices.Clone(x.Vecs[:dim]) // the query of row 0's own document
	queries := map[string]string{}
	for qid := range q {
		queries[qid] = qid
	}
	var exact bytes.Buffer
	search := func(qid string, k int) ([]eval.Hit, error) { return x.Search(q[qid], k), nil }
	if _, err := eval.RunQueries(&exact, search, queries, 50, "t"); err != nil {
		t.Fatal(err)
	}
	for _, code := range []dense.Code{dense.Int8, dense.Binary} {
		prefix := filepath.Join(t.TempDir(), "hnsw")
		out, err := approximate(x, q, 50, prefix, "t", graph{seed: 0, m: 16, efc: 200, all: true, code: code}, false)
		if err != nil {
			t.Fatal(err)
		}
		if !out.(map[string]any)["strongly_connected"].(bool) {
			t.Fatalf("%s: precondition: the graph is not strongly connected", code)
		}
		got, err := os.ReadFile(fmt.Sprintf("%s-ef%d.run", prefix, n))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, exact.Bytes()) {
			t.Errorf("%s: the run at ef = n differs from the exact run", code)
		}
	}
}

// approximate encodes the codes after BuildGraph has arranged the rows in the
// build's order. With a non-zero seed the order is not the corpus's, and
// codes encoded before the build would belong to other rows: the search at
// ef 40 would then find the top 10 about as often as chance, 40 in 1,000
// (internal/dense's TestCodedSearchFindsNeighboursAtSmallEf requires such
// codes to fall below its bounds on rows of the same kind). The bounds are
// that test's.
func TestCodedRunsAtSeed3(t *testing.T) {
	const n, dim = 1000, 64
	r := rand.New(rand.NewPCG(14, 14))
	var rows []float32
	for range n {
		rows = append(rows, unitFrom(r, dim)...)
	}
	q := map[string][]float32{}
	for i := range 50 {
		q[fmt.Sprintf("q%02d", i)] = unitFrom(r, dim)
	}
	for _, c := range []struct {
		code  dense.Code
		bound float64
	}{{dense.Int8, 0.8}, {dense.Binary, 0.25}} {
		code, bound := c.code, c.bound
		x := &dense.Index{Vecs: slices.Clone(rows)}
		for i := range n {
			x.IDs = append(x.IDs, fmt.Sprintf("d%04d", i))
		}
		prefix := filepath.Join(t.TempDir(), "hnsw")
		if _, err := approximate(x, q, 10, prefix, "t", graph{seed: 3, m: 16, efc: 200, efs: []int{40}, code: code}, false); err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(prefix + "-ef40.run")
		if err != nil {
			t.Fatal(err)
		}
		run, err := eval.ReadRun(bytes.NewReader(b))
		if err != nil {
			t.Fatal(err)
		}
		found := 0
		for qid, v := range q {
			want := map[string]bool{}
			for _, h := range x.Search(v, 10) {
				want[h.DocID] = true
			}
			for _, h := range run[qid] {
				if want[h.DocID] {
					found++
				}
			}
		}
		if got := float64(found) / float64(10*len(q)); got < bound {
			t.Errorf("%s, seed 3, ef 40: recall@10 %.3f, below %v", code, got, bound)
		} else {
			t.Logf("%s, seed 3, ef 40: recall@10 %.3f", code, got)
		}
	}
}

// ownData writes, under a temporary directory, a corpus of one's own whose
// document and query IDs are both numbers: four documents, the qrels judging
// relevant to queries 1 and 2 the documents of their own IDs and to query 3
// document 4, and each query's vector its relevant document's. It returns
// the dataset directory and those of the document and query vectors.
func ownData(t *testing.T) (data, docs, queries string) {
	return ownDataJudged(t, "1\t1\t1\n2\t2\t1\n3\t4\t1\n")
}

// ownDataJudged is ownData with the lines of qrels/test.tsv given.
func ownDataJudged(t *testing.T, qrels string) (data, docs, queries string) {
	t.Helper()
	dir := t.TempDir()
	data, docs, queries = filepath.Join(dir, "data"), filepath.Join(dir, "docs"), filepath.Join(dir, "queries")
	if err := os.MkdirAll(filepath.Join(data, "qrels"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(data, "qrels", "test.tsv"), []byte("query-id\tcorpus-id\tscore\n"+qrels), 0o644); err != nil {
		t.Fatal(err)
	}
	e := func(i int) []float32 { v := make([]float32, 4); v[i] = 1; return v }
	if err := dense.WriteFaissFlat(docs, []string{"1", "2", "3", "4"}, slices.Concat(e(0), e(1), e(2), e(3)), 4); err != nil {
		t.Fatal(err)
	}
	if err := dense.WriteFaissFlat(queries, []string{"1", "2", "3"}, slices.Concat(e(0), e(1), e(3)), 4); err != nil {
		t.Fatal(err)
	}
	return data, docs, queries
}

// Leaving out each query's own document would score the queries of ownData
// 0, 0 and 1, an nDCG@10 of 0.3333 where every query finds its relevant
// document first.
func TestQueriesWhoseOwnDocumentIsRelevant(t *testing.T) {
	data, docs, queries := ownData(t)
	err := run(data, docs, queries, "", "", "", filepath.Join(t.TempDir(), "bge.run"), "t", 1000, "", graph{workers: 1}, io.Discard)
	if want := "the qrels judge relevant to 2 queries the document whose ID is the query's, which the run leaves out: 1, 2; give -keep-self to keep it"; err == nil || err.Error() != want {
		t.Fatalf("without -keep-self: %v, want %q", err, want)
	}
}

// With -keep-self the exact run and the HNSW runs of ownData keep each
// query's own document, and every query finds its relevant document first.
func TestKeepSelf(t *testing.T) {
	data, docs, queries := ownData(t)
	dir := t.TempDir()
	gr := graph{m: 16, efc: 200, efs: []int{10, 120}, code: dense.Float32, workers: 1, keepSelf: true}
	if err := run(data, docs, queries, "", "", "", filepath.Join(dir, "bge.run"), "t", 1000, filepath.Join(dir, "hnsw"), gr, io.Discard); err != nil {
		t.Fatal(err)
	}
	qrels, err := beir.Qrels(data, "test")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"bge.run", "hnsw-ef10.run", "hnsw-ef120.run"} {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		r, err := eval.ReadRun(bytes.NewReader(b))
		if err != nil {
			t.Fatal(err)
		}
		if got := eval.Mean(eval.Evaluate(qrels, r)).NDCG10; got != 1 {
			t.Errorf("%s: nDCG@10 %.4f, want 1", name, got)
		}
	}
}

// When the qrels leave a query's own document unjudged or judge it 0, the
// exact run leaves it out and says for how many queries: the exact search
// over ownData's four documents finds each query's own.
func TestQueriesWhoseOwnDocumentIsLeftOut(t *testing.T) {
	data, docs, queries := ownDataJudged(t, "1\t3\t1\n2\t2\t0\n3\t4\t1\n")
	var log bytes.Buffer
	if err := run(data, docs, queries, "", "", "", filepath.Join(t.TempDir(), "bge.run"), "t", 1000, "", graph{workers: 1}, &log); err != nil {
		t.Fatal(err)
	}
	if want := "dense: left out of 3 queries' hits the document whose ID is the query's; give -keep-self to keep it\n"; log.String() != want {
		t.Fatalf("stderr %q, want %q", log.String(), want)
	}
}

// unitFrom is a Gaussian draw of dim values from r, scaled to length 1.
func unitFrom(r *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	var s float64
	for j := range v {
		v[j] = float32(r.NormFloat64())
		s += float64(v[j]) * float64(v[j])
	}
	for j := range v {
		v[j] = float32(float64(v[j]) / math.Sqrt(s))
	}
	return v
}
