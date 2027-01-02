package eval

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// The fixture covers a tie at the top, a graded qrel, a negative (unjudged)
// grade, a query missing from the run, a query whose judgments are all zero,
// a relevant document never retrieved, and a run query absent from qrels.
var (
	fixtureQrels = Qrels{
		"q1": {"d1": 2, "d2": 1, "d3": 0, "d4": -1},
		"q2": {"d1": 1},
		"q3": {"d5": 0},
		"q4": {"d9": 1},
	}
	fixtureRun = `q1 Q0 d3 1 5.0 r
q1 Q0 d1 2 5.0 r
q1 Q0 d2 3 4.0 r
q1 Q0 d4 4 3.0 r
q3 Q0 d5 1 1.0 r
q3 Q0 d6 2 0.5 r
q9 Q0 d1 1 1.0 r
`
	// trec_eval v10.0: trec_eval -c -q -m ndcg_cut.10 -m recall.100 on the fixture.
	fixtureTrecEval = "recall_100            \tq1\t1.0000\n" +
		"ndcg_cut_10           \tq1\t0.6697\n" +
		"recall_100            \tq2\t0.0000\n" +
		"ndcg_cut_10           \tq2\t0.0000\n" +
		"recall_100            \tq3\t0.0000\n" +
		"ndcg_cut_10           \tq3\t0.0000\n" +
		"recall_100            \tq4\t0.0000\n" +
		"ndcg_cut_10           \tq4\t0.0000\n" +
		"recall_100            \tall\t0.2500\n" +
		"ndcg_cut_10           \tall\t0.1674\n"
)

func readFixture(t *testing.T) Run {
	t.Helper()
	run, err := ReadRun(strings.NewReader(fixtureRun))
	if err != nil {
		t.Fatal(err)
	}
	return run
}

func near(a, b float64) bool { return math.Abs(a-b) < 1e-12 }

func TestNDCGBreaksTiesByDocIDDescending(t *testing.T) {
	// d3 (grade 0) and d1 (grade 2) tie; trec_eval ranks d3 first.
	// DCG = 2/log2(3) + 1/log2(4); ideal = 2 + 1/log2(3).
	want := (2/math.Log2(3) + 0.5) / (2 + 1/math.Log2(3))
	got := NDCG(fixtureQrels["q1"], Ranked(readFixture(t)["q1"]), 10)
	if !near(got, want) {
		t.Fatalf("NDCG = %v, want %v", got, want)
	}
}

func TestNDCGCutsRankingAndIdealAtK(t *testing.T) {
	judged := map[string]int{"a": 1, "b": 1, "c": 1}
	ranked := []Hit{{"x", 3}, {"a", 2}, {"b", 1}}
	if got := NDCG(judged, ranked, 1); got != 0 {
		t.Fatalf("NDCG@1 = %v, want 0", got)
	}
	// DCG@2 = 1/log2(3); ideal@2 = 1 + 1/log2(3), with c beyond the cut.
	want := (1 / math.Log2(3)) / (1 + 1/math.Log2(3))
	if got := NDCG(judged, ranked, 2); !near(got, want) {
		t.Fatalf("NDCG@2 = %v, want %v", got, want)
	}
}

func TestRecallCountsPositiveGradesInTopK(t *testing.T) {
	judged := map[string]int{"a": 2, "b": 1, "c": 0, "d": 1}
	ranked := []Hit{{"a", 4}, {"c", 3}, {"b", 2}, {"d", 1}}
	if got := Recall(judged, ranked, 3); !near(got, 2.0/3) {
		t.Fatalf("Recall@3 = %v, want 2/3", got)
	}
}

// With more relevant documents than k, Recall@k divides by all of them, as
// trec_eval's recall.k does, so it stays below 1 with every rank relevant.
func TestRecallDividesByEveryRelevantDocument(t *testing.T) {
	judged := map[string]int{"a": 1, "b": 1, "c": 1, "d": 1, "e": 1}
	ranked := []Hit{{"a", 5}, {"b", 4}, {"c", 3}}
	if got := Recall(judged, ranked, 2); !near(got, 2.0/5) {
		t.Fatalf("Recall@2 = %v, want 2/5", got)
	}
}

func TestEvaluateMatchesTrecEval(t *testing.T) {
	var b bytes.Buffer
	if err := WriteTrecEval(&b, Evaluate(fixtureQrels, readFixture(t))); err != nil {
		t.Fatal(err)
	}
	if b.String() != fixtureTrecEval {
		t.Fatalf("got\n%s\nwant\n%s", b.String(), fixtureTrecEval)
	}
}

// The error is that of the first wrong line, a document listed twice or a
// line that does not parse, whichever comes first.
func TestReadRunRejectsDuplicates(t *testing.T) {
	for run, want := range map[string]string{
		"q1 Q0 d1 1 2.0 r\nq1 Q0 d1 2 1.0 r\n":                                                       "run line 2: document d1 listed twice for query q1",
		"q1 Q0 d2 1 3.0 r\nq2 Q0 d1 1 2.0 r\nq1 Q0 d1 2 1.0 r\nq2 Q0 d1 2 1.0 r\nq1 Q0 d2 3 0.5 r\n": "run line 4: document d1 listed twice for query q2",
		"q1 Q0 d1 1 2.0 r\nq1 Q0 d1 2 1.0 r\nq1 Q0 d1 3 x r\n":                                       "run line 2: document d1 listed twice for query q1",
		"q1 Q0 d1 1 2.0 r\nq1 Q0 d2 2 1.0\nq1 Q0 d1 3 1.0 r\n":                                       "run line 2: want 6 fields, got 5",
		"q1 Q0 d1 1 2.0 r\nq1 Q0 d1 2 1.0 r\n\ufeffq1 Q0 d2 3 0.5 r\n":                               "run line 2: document d1 listed twice for query q1",
	} {
		if _, err := ReadRun(strings.NewReader(run)); err == nil || err.Error() != want {
			t.Errorf("%q: got %v, want %s", run, err, want)
		}
	}
}

// A leading byte order mark is no part of the first query's ID.
func TestReadersSkipAByteOrderMark(t *testing.T) {
	if run, err := ReadRun(strings.NewReader("\ufeff" + fixtureRun)); err != nil || !reflect.DeepEqual(run, readFixture(t)) {
		t.Errorf("ReadRun = %v, %v", run, err)
	}
	if q, err := ReadQrels(strings.NewReader("\ufeffq1 0 d1 2\n")); err != nil || !reflect.DeepEqual(q, Qrels{"q1": {"d1": 2}}) {
		t.Errorf("ReadQrels = %v, %v", q, err)
	}
}

// A byte order mark that starts a line after the first, as where two files
// that each start with one are joined, is an error on its line: it would
// join the line's query ID and make it a query no other file has.
func TestReadersRejectAByteOrderMarkInsideTheFile(t *testing.T) {
	want := "line 3: a UTF-8 byte order mark starts the line, as where two files that each start with one are joined"
	if _, err := ReadRun(strings.NewReader("\ufeffq1 Q0 d1 1 2.0 r\nq1 Q0 d2 2 1.0 r\n\ufeffq1 Q0 d3 3 0.5 r\nq1 Q0 d1 4 0.1 r\n")); err == nil || err.Error() != "run "+want {
		t.Errorf("ReadRun: got %v, want run %s", err, want)
	}
	if _, err := ReadQrels(strings.NewReader("\ufeffq1 0 d1 2\nq1 0 d2 0\n\ufeffq2 0 d1 1\n")); err == nil || err.Error() != "qrels "+want {
		t.Errorf("ReadQrels: got %v, want qrels %s", err, want)
	}
}

func TestReadRunRejectsShortLines(t *testing.T) {
	if _, err := ReadRun(strings.NewReader("q1 Q0 d1 1 2.0\n")); err == nil {
		t.Fatal("want an error for a line with five fields")
	}
}

func TestWriteRunRoundTrips(t *testing.T) {
	hits := []Hit{{"d2", 12.3456}, {"d1", 0.5}}
	var b bytes.Buffer
	if err := WriteRun(&b, "q1", hits, "bm25"); err != nil {
		t.Fatal(err)
	}
	want := "q1 Q0 d2 1 12.345600 bm25\nq1 Q0 d1 2 0.500000 bm25\n"
	if b.String() != want {
		t.Fatalf("got %q, want %q", b.String(), want)
	}
	run, err := ReadRun(&b)
	if err != nil {
		t.Fatal(err)
	}
	if got := run["q1"]; len(got) != 2 || got[0] != hits[0] || got[1] != hits[1] {
		t.Fatalf("round trip gave %v", got)
	}
}

// Go's math.Log2 of 3 and of 9, the discounts of ranks 2 and 8, is one unit
// in the last place above C's, which moves these values across a rounding
// boundary. trec_eval v10.0, trec_eval -c -q -m ndcg_cut.10, prints 0.6313
// for x of grade 19219 at rank 1 and y of grade 36111454 at rank 2, and
// 0.8305 for x of grade 19817842 at rank 1 and y of grade 16116376 at rank
// 8, below six documents the qrels do not judge, where Go's log2(9) gives
// 0.8304.
func TestNDCGDiscountsMatchCLibm(t *testing.T) {
	for _, c := range []struct {
		judged map[string]int
		ranked []Hit
		want   string
	}{
		{map[string]int{"x": 19219, "y": 36111454}, []Hit{{"x", 2}, {"y", 1}}, "0.6313"},
		{map[string]int{"x": 19817842, "y": 16116376}, []Hit{{"x", 8}, {"n2", 7}, {"n3", 6}, {"n4", 5}, {"n5", 4}, {"n6", 3}, {"n7", 2}, {"y", 1}}, "0.8305"},
	} {
		if got := fmt.Sprintf("%6.4f", NDCG(c.judged, c.ranked, 10)); got != c.want {
			t.Errorf("NDCG of %v = %s, want %s", c.judged, got, c.want)
		}
	}
}

// Beyond rank 10, where math.Log2 gives the discounts, nDCG@20 of one query
// whose relevant documents, of grades 3, 2, 1, 2 and 1, stand at ranks 11,
// 13, 15, 17 and 20, among documents unjudged or judged 0.
func TestNDCGBeyondRankTen(t *testing.T) {
	judged := map[string]int{"d11": 3, "d13": 2, "d15": 1, "d17": 2, "d20": 1}
	var ranked []Hit
	for r := 1; r <= 20; r++ {
		id := fmt.Sprintf("d%02d", r)
		if _, ok := judged[id]; !ok && r%2 == 0 {
			judged[id] = 0
		}
		ranked = append(ranked, Hit{id, float64(100 - r)})
	}
	// trec_eval v10.0, trec_eval -c -q -m ndcg_cut.20, prints 0.3815.
	if got := fmt.Sprintf("%6.4f", NDCG(judged, ranked, 20)); got != "0.3815" {
		t.Fatalf("NDCG@20 = %s, want 0.3815", got)
	}
}

func TestReadRunRejectsNonFiniteScores(t *testing.T) {
	for _, s := range []string{"nan", "inf", "-Inf"} {
		if _, err := ReadRun(strings.NewReader("q1 Q0 d1 1 " + s + " r\n")); err == nil {
			t.Errorf("want an error for score %s", s)
		}
		if _, err := ReadRun(strings.NewReader(`{"q1": {"d1": "` + s + `"}}`)); err == nil {
			t.Errorf("want an error for score %s in JSON", s)
		}
	}
}

func TestOverlapRanksBothListsAsTrecEval(t *testing.T) {
	exact := []Hit{{"a", 0.9}, {"b", 0.8}, {"c", 0.8}, {"d", 0.7}}
	approx := []Hit{{"e", 0.75}, {"c", 0.8}, {"a", 0.9}}
	// trec_eval puts c before b (equal scores, ID descending), so the exact
	// top 2 is {a, c} and the approximate list holds both; the exact top 3,
	// {a, c, b}, shares a and c with the approximate top 3, {a, c, e}.
	for _, tc := range []struct {
		k    int
		want float64
	}{{2, 1}, {3, 2.0 / 3}} {
		if got := Overlap(exact, approx, tc.k); math.Abs(got-tc.want) > 1e-12 {
			t.Errorf("Overlap(k=%d) = %v, want %v", tc.k, got, tc.want)
		}
	}
}

func TestPairedIntervalPairsTheQueries(t *testing.T) {
	// Every query gains 0.1 over very different baselines, so a paired
	// interval is exactly 0.1, whatever the spread of the baselines.
	var a, b []float64
	for i := range 50 {
		x := float64(i%7) / 7
		a, b = append(a, x+0.1), append(b, x)
	}
	lo, hi := PairedInterval(a, b, 10000)
	if math.Abs(lo-0.1) > 1e-9 || math.Abs(hi-0.1) > 1e-9 {
		t.Fatalf("PairedInterval = [%v, %v], want [0.1, 0.1]", lo, hi)
	}
}

// The interval is the 251st and the 9,750th of the 10,000 means, sorted,
// of draws made as PairedInterval makes them.
func TestPairedIntervalQuantiles(t *testing.T) {
	var a, b []float64
	for i := range 50 {
		a, b = append(a, math.Sin(float64(i))), append(b, math.Cos(float64(i)))
	}
	r := rand.New(rand.NewPCG(1, 2))
	means := make([]float64, 10000)
	for s := range means {
		var sum float64
		for range a {
			i := r.IntN(len(a))
			sum += a[i] - b[i]
		}
		means[s] = sum / float64(len(a))
	}
	slices.Sort(means)
	if lo, hi := PairedInterval(a, b, 10000); lo != means[250] || hi != means[9749] {
		t.Fatalf("PairedInterval = [%v, %v], want [%v, %v]", lo, hi, means[250], means[9749])
	}
}

// A score with a decimal comma, as a spreadsheet or a printf in many locales
// writes it, and a grade of 1.0 are errors in the file's words, not in those of
// Go's strconv.
func TestNumbersThatCannotBeRead(t *testing.T) {
	_, err := ReadRun(strings.NewReader("q1 Q0 d1 1 0,9 r\n"))
	if want := `run line 1: the score "0,9" cannot be read as a number; write a point before the decimals and nothing between the digits, as in 1234.5`; err == nil || err.Error() != want {
		t.Errorf("got %v, want %s", err, want)
	}
	_, err = ReadQrels(strings.NewReader("q1 0 d1 1.0\n"))
	if want := `qrels line 1: the grade "1.0" cannot be read as a whole number`; err == nil || err.Error() != want {
		t.Errorf("got %v, want %s", err, want)
	}
}

// A grade that is not an integer is an error that names its line: read as a
// number and cut to an integer, 0.5 would be a grade of 0.
func TestReadQrelsRejectsAGradeThatIsNoInteger(t *testing.T) {
	for _, grade := range []string{"0.5", "1.0", "1e0"} {
		if _, err := ReadQrels(strings.NewReader("q1 0 d1 1\nq1 0 d2 " + grade + "\n")); err == nil || !strings.HasPrefix(err.Error(), "qrels line 2: ") {
			t.Errorf("grade %s: got %v, want an error on qrels line 2", grade, err)
		}
		if _, err := ReadQrels(strings.NewReader(`{"q1": {"d1": 1, "d2": ` + grade + `}}`)); err == nil || !strings.HasPrefix(err.Error(), "query q1, document d2: the grade ") {
			t.Errorf("grade %s in JSON: got %v, want an error on q1 and d2", grade, err)
		}
	}
}

// The quantiles of Student's t at 0.975 to within 2e-15 relatively for 9
// degrees of freedom and fewer, from mpmath's incomplete beta function at 40
// digits, and to within 4e-13 up to 3,451, NQ's queries less one; and at
// smaller tails, the first above the 16 at which the search for it starts.
func TestTQuantile(t *testing.T) {
	for _, c := range []struct {
		df   int
		tail float64
		want float64
		tol  float64
	}{
		{1, 0.025, 12.70620473617470464602168, 2e-15}, {2, 0.025, 4.302652729749463852320944, 2e-15}, {5, 0.025, 2.570581835636315514696246, 2e-15},
		{9, 0.025, 2.26215716279820554260777, 2e-15}, {29, 0.025, 2.045229642132704298193772, 1e-14}, {99, 0.025, 1.984216951586417495104622, 1e-14},
		{3451, 0.025, 1.960651637198245935556104, 4e-13},
		{1, 0.00625, 50.92303663648553483924064, 1e-13}, {7, 0.00625, 3.335294939817079798228783, 1e-14}, {31, 0.00625, 2.65191268903080043390475, 1e-14},
		{49, 0.0025, 2.939729818420928052496601, 1e-13}, {3451, 0.0025, 2.80884047553137784937818, 4e-12},
	} {
		if got := tQuantile(c.df, c.tail); math.Abs(got-c.want) > c.tol*c.want {
			t.Errorf("tQuantile(%d, %g) = %v, want %v", c.df, c.tail, got, c.want)
		}
	}
}

// With six changes of 1 to 6, the mean is 3.5 and their standard deviation
// √3.5, so the interval is 3.5 ± t·√(3.5/6), with t of 5 degrees of freedom
// 2.5705818356363155; with every change equal, it is that change.
func TestPairedTInterval(t *testing.T) {
	lo, hi := PairedTInterval([]float64{1, 2, 3, 4, 5, 6}, make([]float64, 6), 0.025)
	if h := 2.5705818356363155 * math.Sqrt(3.5/6); math.Abs(lo-(3.5-h)) > 1e-14 || math.Abs(hi-(3.5+h)) > 1e-14 {
		t.Errorf("PairedTInterval = [%v, %v], want [%v, %v]", lo, hi, 3.5-h, 3.5+h)
	}
	if lo, hi := PairedTInterval([]float64{0.5, 0.5, 0.5}, []float64{1, 1, 1}, 0.025); lo != -0.5 || hi != -0.5 {
		t.Errorf("PairedTInterval of equal changes = [%v, %v], want [-0.5, -0.5]", lo, hi)
	}
}

func TestReadQrelsReadsTrecFormat(t *testing.T) {
	q, err := ReadQrels(strings.NewReader("q1 0 d1 2\nq1 0 d2 0\n\nq2 0 d1 -1\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(q) != 2 || q["q1"]["d1"] != 2 || q["q1"]["d2"] != 0 || q["q2"]["d1"] != -1 {
		t.Fatalf("got %v", q)
	}
	for name, in := range map[string]string{
		"short":     "q1 0 d1\n",
		"grade":     "q1 0 d1 x\n",
		"duplicate": "q1 0 d1 1\nq1 0 d1 2\n",
	} {
		if _, err := ReadQrels(strings.NewReader(in)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// BEIR's qrels, a header line and then query ID, document ID and grade
// separated by tabs, read as TREC qrels with iteration 0; the header is line
// 1 of an error's line number. A first line that is no header is a TREC line.
func TestReadQrelsReadsBEIRFormat(t *testing.T) {
	q, err := ReadQrels(strings.NewReader("query-id\tcorpus-id\tscore\r\nq1\td1\t2\r\nq1\td2\t0\r\n\r\nq2\td1\t-1\r\n"))
	if err != nil || !reflect.DeepEqual(q, Qrels{"q1": {"d1": 2, "d2": 0}, "q2": {"d1": -1}}) {
		t.Fatalf("got %v, %v", q, err)
	}
	for in, want := range map[string]string{
		"query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\t0\td2\t1\n": "qrels line 3: want 3 fields, got 4; if an ID holds a space, write the file as JSON, which takes any ID: {\"q1\": {\"d1\": 1}}, with a grade for each document of a query",
		"query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td1\t2\n":    "qrels line 3: document d1 judged twice for query q1",
		"q1\td1\t1\nquery-id\tcorpus-id\tscore\n":               "qrels line 1: want 4 fields, got 3",
	} {
		if _, err := ReadQrels(strings.NewReader(in)); err == nil || err.Error() != want {
			t.Errorf("%q: error %v, want %s", in, err, want)
		}
	}
}

// A file that starts as a JSON object is read as one, and any other whose first
// line does not parse is named JSON or CSV by how it starts, whatever the fields
// of the line count to. A file of neither form keeps the error of its line. IDs
// that hold a brace or commas read.
func TestFormOfAFileThatIsNoTrecFile(t *testing.T) {
	const another, csv = " is JSON of another form", " is CSV; "
	for _, c := range []struct{ text, want string }{
		{`{"qid": "q1", "docid": "d1", "score": 1.5}` + "\n", another},
		{`[{"qid": "q1"}]`, another},
		{"[\n  [\"q1\", \"d1\", 1.5]\n]", another},
		{`{"q1`, another},
		{`{"q1": {"d1": 1}, "q1": {"d2": 1}}`, `duplicate object member name "q1"`},
		{`{"q1": {"d1": 1, "d2": 1, "d1": 2}}`, `duplicate object member name "d1" within "/q1"`},
		{`{"q1": {"d1": NaN}}`, "invalid character 'N'"},
		{`{"q1": {"d1": null}}`, `query q1, document d1: the `},
		{`{"q1": {"d1": 1}`, "unexpected EOF"},
		{`{"q1": {"d1": 1}}` + "\n" + `{"q2": {"d1": 1}}`, " holds a second JSON value after the first"},
		{"query_id,doc_id,score\n", csv},
		{"q1, Q0, d1, 1, 1.5, t\n", csv},
		{`"query id","doc id","score"` + "\n", csv},
		{"[1] Q0 d1 1 1.5\n", " line 1: "},
		{"a,b,c Q0 d1 1 1.5\n", " line 1: "},
		{"q1 Q0 d1 1 1.5 t\nq2,Q0,d1,1,1.5,t\n", " line "},
		{"q1,d1\n", " line 1: "},
	} {
		_, runErr := ReadRun(strings.NewReader(c.text))
		_, qrelsErr := ReadQrels(strings.NewReader(c.text))
		for kind, err := range map[string]error{"run": runErr, "qrels": qrelsErr} {
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("%s %q: %v, want %q", kind, c.text, err, c.want)
			}
		}
	}
	// Once a line has parsed, the file is TREC's, whatever its first ID.
	for _, id := range []string{`{"q"}`, "a,b,c,d,e,f"} {
		if _, err := ReadRun(strings.NewReader(id + " Q0 d1 1 1.5 t\nq2 Q0 d1 1 1.5\n")); err == nil || !strings.HasPrefix(err.Error(), "run line 2: ") {
			t.Errorf("ReadRun, a bad line after %s: %v", id, err)
		}
		if _, err := ReadQrels(strings.NewReader(id + " 0 d1 1\nq2 0 d1\n")); err == nil || !strings.HasPrefix(err.Error(), "qrels line 2: ") {
			t.Errorf("ReadQrels, a bad line after %s: %v", id, err)
		}
	}
	if run, err := ReadRun(strings.NewReader("{q} Q0 a,b,c 1 2.0 t\n")); err != nil || len(run["{q}"]) != 1 {
		t.Errorf("ReadRun = %v, %v", run, err)
	}
	if q, err := ReadQrels(strings.NewReader("{q} 0 a,b,c 1\n")); err != nil || q["{q}"]["a,b,c"] != 1 {
		t.Errorf("ReadQrels = %v, %v", q, err)
	}
}

// A run and qrels in JSON, past a byte order mark and over lines: a query
// without a document is one that a run holds and that qrels do not judge.
func TestReadersReadJSON(t *testing.T) {
	run, err := ReadRun(strings.NewReader("\ufeff\n{\n\"q 1\": {\"d 1\": 1.5, \"d2\": -2e1}, \"q2\": {}}\n"))
	if want := (Run{"q 1": {{"d 1", 1.5}, {"d2", -20}}, "q2": {}}); err != nil || !reflect.DeepEqual(run, want) {
		t.Errorf("ReadRun = %v, %v, want %v", run, err, want)
	}
	// Lists of documents, the best first, with their texts or without.
	var texts []string
	run, err = ReadRunEach(strings.NewReader(`{"q1": [{"id": "b", "text": "B", "score": 1}, {"id": "a"}], "q2": [], "q3": {"d1": 1}, "queries": [{"id": "c", "text": "C"}]}`), func(Queries) {}, func(string, string, float64) {},
		func(qid, doc, text string, place int) { texts = append(texts, fmt.Sprint(qid, doc, text, place)) })
	if want := (Run{"q1": {{"b", 0}, {"a", -1}}, "q2": {}, "q3": {{"d1", 1}}, "queries": {{"c", 0}}}); err != nil || !reflect.DeepEqual(run, want) || !slices.Equal(texts, []string{"q1bB0", "q1a1", "queriescC0"}) {
		t.Errorf("ReadRunEach = %v, %q, %v, want %v", run, texts, err, want)
	}
	for list, want := range map[string]string{`[{"id": "a"}, {"text": "A"}]`: `query q1: document 2 has no "id"; write the run file as {`, `[{"id": "a"}, {"id": "a"}]`: "query q1: document a listed twice; ", `[{"id": 7}]`: "query q1: ", `["a"]`: "query q1: "} {
		if _, err := ReadRun(strings.NewReader(`{"q1": ` + list + `}`)); err == nil || !strings.HasPrefix(err.Error(), want) {
			t.Errorf("%s: %v, want %q", list, err, want)
		}
	}
	// The scores of a list say another order where they both rise and fall, in a list of ten
	// documents or more twice each: one rise is where a reranker stopped (D142).
	for scores, want := range map[string]string{"0.3 0.9 0.5": "query q1: the scores of the list rise at document 1 and fall at 2, ",
		"0.9 0.7 0.5 0.3 0.1 21 19 15 12": "", "0.9 0.7 0.5 0.3 21 19 15 12": "query q1: the scores of the list rise at document 4 and fall at 7, ",
		"0.9 0.7 0.5 0.8 0.1 21 19 15 12": "query q1: the scores of the list rise at document 5 and fall at 8, ", "3 2 2 1": "", "1 2 2 3": "", "1 1 1": "", "3 null 1 2": "", `"1" "3" "2"`: "", "3 2": ""} {
		var list []string
		for i, s := range strings.Fields(scores) {
			list = append(list, fmt.Sprintf(`{"id": "%d", "score": %s}`, i, s))
		}
		run, err := ReadRun(strings.NewReader(`{"q1": [` + strings.Join(append(list, `{"id": "last"}`), ", ") + `]}`))
		if (err == nil) != (want == "") || err != nil && !strings.HasPrefix(err.Error(), want) || err == nil && !reflect.DeepEqual(run["q1"][len(list)], Hit{"last", float64(-len(list))}) {
			t.Errorf("%s: %v, %v, want %q", scores, run, err, want)
		}
	}
	// A query may have the ID under which an engine puts its error.
	run, err = ReadRun(strings.NewReader(`{"q1": {"d1": 1}, "error": {"d1": 2, "reason": 1}}`))
	if want := (Run{"q1": {{"d1", 1}}, "error": {{"d1", 2}, {"reason", 1}}}); err != nil || !reflect.DeepEqual(run, want) {
		t.Errorf("ReadRun = %v, %v, want %v", run, err, want)
	}
	q, err := ReadQrels(strings.NewReader("\ufeff\n{\n\"q 1\": {\"d 1\": 2, \"d2\": 0}, \"q2\": {}}\n"))
	if want := (Qrels{"q 1": {"d 1": 2, "d2": 0}}); err != nil || !reflect.DeepEqual(q, want) {
		t.Errorf("ReadQrels = %v, %v, want %v", q, err, want)
	}
}

// P(X >= k) for X binomial with n trials of probability 1/2, by hand: one
// sequence of 2^n for k = n, all of them for k = 0, and for 3 of 4 the 4 + 1
// of 16. 83 of 563 is the lower tail's complement, 1 to nine digits, and
// 3,000 of 6,000 is half of 1 + P(X = 3,000), beyond the range of 2^-n in
// float64.
func TestSignTestP(t *testing.T) {
	for _, c := range []struct {
		k, n int
		want float64
	}{{0, 0, 1}, {0, 7, 1}, {5, 5, 1. / 32}, {6, 6, 1. / 64}, {3, 4, 5. / 16}, {16, 19, 1160. / 524288}, {83, 563, 1}, {3000, 6000, 0.5051501}} {
		if got := SignTestP(c.k, c.n); math.Abs(got-c.want) > 1e-7 {
			t.Errorf("SignTestP(%d, %d) = %v, want %v", c.k, c.n, got, c.want)
		}
	}
}
