package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// results writes a run as the lists of a JSON file: n queries q1, q2 and on, and for each
// the documents that docs gives it, best first, with their text.
func results(n int, docs func(q int) string) string {
	run := map[string][]passage{}
	for q := 1; q <= n; q++ {
		id := fmt.Sprintf("q%d", q)
		run[id] = []passage{}
		for d := range strings.FieldsSeq(docs(q)) {
			run[id] = append(run[id], passage{d, "text of " + d})
		}
	}
	b, err := json.Marshal(run)
	if err != nil {
		panic(err) // strings always have a JSON form
	}
	return string(b)
}

// questions writes the texts of q1 to qn.
func questions(n int) string {
	texts := map[string]string{}
	for q := 1; q <= n; q++ {
		texts[fmt.Sprintf("q%d", q)] = fmt.Sprintf("question %d", q)
	}
	b, err := json.Marshal(texts)
	if err != nil {
		panic(err)
	}
	return string(b)
}

// withPage runs the gate with -judge, and without -qrels where f has none, and returns its
// exit status, its report, its summary and the sheet of the page.
func withPage(t *testing.T, f map[string]string, extra ...string) (int, report, string, sheet) {
	t.Helper()
	page := filepath.Join(t.TempDir(), "judge.html")
	args := append([]string{"-queries", f["queries"], "-baseline", f["baseline"], "-candidate", f["candidate"], "-judge", page}, extra...)
	if f["qrels"] != "" {
		args = append(args, "-qrels", f["qrels"])
	}
	var stdout, stderr bytes.Buffer
	code := gate(args, &stdout, &stderr)
	var rep report
	var s sheet
	if code != 1 {
		b, err := os.ReadFile(page)
		if err != nil {
			t.Fatal(err)
		}
		data := regexp.MustCompile(`(?s)<script id="data" type="application/json">(.*?)</script>`).FindSubmatch(b)
		if data == nil || json.Unmarshal(data[1], &s) != nil || json.Unmarshal(stdout.Bytes(), &rep) != nil {
			t.Fatalf("no data in the page or no report\n%s", stderr.String())
		}
	}
	return code, rep, strings.ReplaceAll(stderr.String(), page, "PAGE"), s
}

// pool is the documents of each query of a sheet.
func (s sheet) pool() map[string][]string {
	out := map[string][]string{}
	for _, q := range s.Questions {
		for _, d := range q.Documents {
			out[q.ID] = append(out[q.ID], d.ID)
		}
		slices.Sort(out[q.ID])
	}
	return out
}

// From two lists of results and the questions to a verdict, and on to the next
// candidate. The page of the first look holds the first 2 documents of both runs, each
// once. Once 8 of 20 queries are judged, the gate asks for the 12 others, and for a new
// candidate for its new documents alone.
func TestFromResultsToAVerdict(t *testing.T) {
	// The right answer stands first for the odd queries in one run and for the even in the other.
	turned := func(odd int) func(q int) string {
		return func(q int) string {
			if q%2 == odd {
				return fmt.Sprintf("good%d other%d deep%d", q, q, q)
			}
			return fmt.Sprintf("new%d good%d deep%d", q, q, q)
		}
	}
	f := files(t, map[string]string{"queries": questions(20), "baseline": results(20, turned(1)), "candidate": results(20, turned(0))})
	code, rep, summary, s := withPage(t, f, "-k", "2")
	if want := "gate: cannot tell: nobody has judged a document yet; PAGE holds 60 documents of 20 queries to judge, in a browser\n"; code != 3 || summary != want || len(rep.ToJudge) != 60 || rep.Verdict != cannotTell {
		t.Fatalf("first look: exit %d, %d to judge, %q, want %q", code, len(rep.ToJudge), summary, want)
	}
	if got, want := rep.ToJudge[0], (unseen{"q1", "question 1", "good1", "text of good1", 1, 2}); got != want {
		t.Errorf("to_judge starts with %+v, want %+v", got, want)
	}
	pool := s.pool()
	if want := []string{"good7", "new7", "other7"}; len(pool) != 20 || !slices.Equal(pool["q7"], want) || len(s.Qrels) != 0 {
		t.Errorf("first look: %d queries, q7 %v, want %v", len(pool), pool["q7"], want)
	}
	// The grades that the page saves, of its first n queries.
	grade := func(s sheet, n int) string {
		for _, q := range s.Questions[:n] {
			if s.Qrels[q.ID] == nil {
				s.Qrels[q.ID] = map[string]int{}
			}
			for _, d := range q.Documents {
				s.Qrels[q.ID][d.ID] = map[bool]int{true: 1}[strings.HasPrefix(d.ID, "good")]
			}
		}
		b, err := json.Marshal(s.Qrels)
		if err != nil {
			t.Fatal(err)
		}
		return files(t, map[string]string{"qrels.json": string(b)})["qrels.json"]
	}
	// Whatever the last line asks for, each document on the page has its text.
	texts := func(s sheet) bool {
		return !slices.ContainsFunc(s.Questions, func(q question) bool {
			return slices.ContainsFunc(q.Documents, func(d passage) bool { return d.Text != "text of "+d.ID })
		})
	}
	f["qrels"] = grade(s, 8)
	code, rep, summary, s = withPage(t, f, "-k", "2", "-max-loss", "0.3")
	if want := "; PAGE holds 36 documents of 12 queries to judge, in a browser\n"; code != 3 || !texts(s) || rep.Queries != 8 || len(rep.ToJudge) != 0 || !strings.HasSuffix(summary, want) {
		t.Fatalf("8 judged: exit %d, %d queries, want %q in\n%s", code, rep.Queries, want, summary)
	}
	f["qrels"] = grade(s, 12)
	code, rep, summary, s = withPage(t, f, "-k", "2", "-max-loss", "0.3")
	if code != 0 || rep.Queries != 20 || len(s.Questions) != 0 || strings.Contains(summary, "PAGE") {
		t.Errorf("all judged: exit %d, %d queries, %d on the page\n%s", code, rep.Queries, len(s.Questions), summary)
	}
	f["candidate"] = files(t, map[string]string{"c": strings.Replace(results(20, func(q int) string { return fmt.Sprintf("next%d good%d", q, q) }), "text of good3", "cut anew", 1)})["c"]
	code, _, summary, s = withPage(t, f, "-k", "2")
	if code != 3 || !texts(s) || !strings.Contains(summary, "gate: documents with another text in another run: 1, good3; ") || len(s.pool()) != 20 || !slices.Equal(s.pool()["q3"], []string{"next3"}) || s.Qrels["q3"]["good3"] != 1 {
		t.Errorf("a new candidate: exit %d, %v\n%s", code, s.pool(), summary)
	}
}

// Nothing on the page tells the runs apart: with the two in each other's place it is the
// same, byte for byte, and its order is neither that of the places nor that of the IDs.
func TestPageDoesNotTellTheRunsApart(t *testing.T) {
	first := files(t, map[string]string{"queries": questions(12), "baseline": results(12, func(int) string { return "a b c d" }), "candidate": results(12, func(int) string { return "e f b g" })})
	_, _, _, s := withPage(t, first)
	_, _, _, other := withPage(t, map[string]string{"queries": first["queries"], "baseline": first["candidate"], "candidate": first["baseline"]})
	if !reflect.DeepEqual(s, other) {
		t.Errorf("the page with the runs in each other's place differs")
	}
	var qids []string
	starts := map[string]bool{}
	for _, q := range s.Questions {
		qids = append(qids, q.ID)
		starts[q.Documents[0].ID] = true
	}
	if slices.IsSorted(qids) || len(starts) < 4 {
		t.Errorf("queries %v, first documents %v", qids, starts)
	}
	// Another document, or another text, is another page, whose grades a browser keeps apart.
	changed := files(t, map[string]string{"c": strings.Replace(results(12, func(int) string { return "e f b g" }), "text of e", "another", 1)})
	if _, _, _, c := withPage(t, map[string]string{"queries": first["queries"], "baseline": first["baseline"], "candidate": changed["c"]}); c.Name == s.Name {
		t.Error("another text has the same name")
	}
}

// No more than the first 300 of to_judge go on the page, as the last line asks.
func TestPageHoldsTheFirstDocumentsToJudge(t *testing.T) {
	many := func(q int) string { return strings.Repeat(" ", q%2) + fmt.Sprintf("n1 n2 n3 n4 n5 n6 n7 n8 good%d", q) }
	f := files(t, map[string]string{"queries": questions(40), "baseline": results(40, func(q int) string { return fmt.Sprintf("good%d", q) }), "candidate": results(40, many)})
	f["qrels"] = files(t, map[string]string{"q": strings.ReplaceAll(relevantAlone(40), " r", " good")})["q"]
	code, rep, summary, s := withPage(t, f)
	if code != 3 || len(rep.ToJudge) != 320 || !strings.HasSuffix(summary, "judge the first 300 and gate again; PAGE holds 300 documents of 40 queries to judge, in a browser\n") {
		t.Errorf("exit %d, %d to judge\n%s", code, len(rep.ToJudge), summary)
	}
	if len(s.pool()["q1"])+len(s.pool()["q40"]) != 15 { // place 8 of q40, q5 and on by ID is past the first 300
		t.Errorf("q1 %v, q40 %v", s.pool()["q1"], s.pool()["q40"])
	}
}

// A pass that hangs on documents of the serving search alone needs all of them judged
// before the next run, so the page holds them all, however many they are (D136).
func TestPageHoldsAllThatAPassHangsOn(t *testing.T) {
	f := files(t, map[string]string{"queries": questions(40), "qrels": lines(40, judged1, same("known")) + lines(40, judged0, same("bad")),
		"baseline": results(40, func(int) string { return "n1 n2 n3 n4 n5 n6 n7 n8 known" }), "candidate": results(40, func(int) string { return "known bad" })})
	code, rep, summary, s := withPage(t, f)
	if want := "; judge all 320 that to_judge in the report lists, then gate again; PAGE holds 320 documents of 40 queries to judge, in a browser\n"; code != 3 || !strings.HasSuffix(summary, want) || rep.ToJudge[0].Text != "text of n1" {
		t.Errorf("exit %d, first %+v, want %q in\n%s", code, rep.ToJudge[0], want, summary)
	}
	for qid, docs := range s.pool() {
		if len(docs) != 8 {
			t.Errorf("%s: %v", qid, docs)
		}
	}
	// Past a depth of 10 the top 10 counts as well (D139). The page has all documents down
	// to place k, so once it is judged the gate asks for none again.
	const ten = "known b1 b2 b3 b4 b5 b6 b7 b8 b9"
	f = files(t, map[string]string{"queries": questions(40), "qrels": lines(40, judged1, same("known")) + lines(40, judged0, same(ten[6:])),
		"baseline": results(40, func(int) string {
			return "known " + strings.ReplaceAll(ten[6:], "b", "n") + strings.ReplaceAll(ten[5:], "b", "m")
		}),
		"candidate": results(40, func(int) string { return ten + strings.ReplaceAll(ten[5:], "b", "c") })})
	code, _, summary, s = withPage(t, f, "-k", "19")
	if want := ": 0.9000 of the top 10 in " + f["baseline"] + ", and 0.0000 in the candidate's; judge all 720 that to_judge in the report lists, then gate again; PAGE holds 720 documents of 40 queries to judge, in a browser\n"; code != 3 || !strings.HasSuffix(summary, want) {
		t.Fatalf("-k 19: exit %d, want %q in\n%s", code, want, summary)
	}
	for _, q := range s.Questions {
		for _, d := range q.Documents {
			s.Qrels[q.ID][d.ID] = 0
		}
	}
	b, err := json.Marshal(s.Qrels)
	if err != nil {
		t.Fatal(err)
	}
	f["qrels"] = files(t, map[string]string{"qrels.json": string(b)})["qrels.json"]
	if code, rep, summary, s := withPage(t, f, "-k", "19"); code != 0 || len(rep.ToJudge)+len(s.Questions) != 0 {
		t.Errorf("-k 19, all judged: exit %d, %d to judge\n%s", code, len(rep.ToJudge), summary)
	}
}

// The first look holds what the user saw: the first hits of a sorted _msearch, and not
// those with the highest scores, with the line that says so (D135).
func TestFirstLookInTheOrderOfTheHits(t *testing.T) {
	f := files(t, map[string]string{"queries": questions(1), "baseline": results(1, func(int) string { return "a" }), "candidate": `{"queries": {"q1": "question 1"}, "responses": [{"timed_out": false, "_shards": {"total": 1, "successful": 1}, "hits": {"hits": [{"_id": "seen", "_score": 1}, {"_id": "below", "_score": 2}]}}]}`})
	_, _, summary, s := withPage(t, f, "-k", "1")
	want := "gate hint: " + f["candidate"] + ": in 1 of its 1 queries a hit has a higher score than one before it, as with sort, so every query has the order of its hits\ngate: cannot tell: nobody has judged a document yet; "
	if !strings.HasPrefix(summary, want) || !slices.Equal(s.pool()["q1"], []string{"a", "seen"}) {
		t.Errorf("the page holds %v, want %q in\n%s", s.pool()["q1"], want, summary)
	}
}

// What the first look cannot do without, and the two forms of a search that found nothing.
func TestFirstLookNeedsTheTwoRunsOfEachQuestion(t *testing.T) {
	two, one := results(2, func(int) string { return "a" }), results(1, func(int) string { return "b" })
	for name, c := range map[string]struct{ queries, candidate, want string }{
		"no texts":      {"", two, "-judge shows each question beside its documents, so give the texts with -queries, "},
		"a query lacks": {questions(2), one, "CAND lacks 1 of the 2 queries: q2 \"question 2\"; run the search on them; only for a query that it was run on and found nothing for, write \"q2\": [], or the line \"q2 Q0 none 1 0 none\"\n"},
		"other IDs":     {questions(2), strings.ReplaceAll(two, "\"q", "\"Q"), "CAND lacks 2 of the 2 queries: q1 \"question 1\", q2 \"question 2\"; it holds others, such as Q1 where the queries have q1; write the same IDs in every file, or run the search on those that it lacks; only for a query "},
		"no result":     {questions(2), `{"q1": [], "q2": []}`, "gate hint: CAND holds no document for any query, so the page has those of the other run alone; check the file before you judge\ngate: cannot tell: "},
		"distances":     {questions(1), "q1 Q0 a 1 0.1 t\nq1 Q0 b 2 0.2 t\n", "CAND: the score rises with the rank "},
		"a reranker":    {questions(1), "q1 Q0 a 1 2 t\nq1 Q0 b 2 3 t\nq1 Q0 c 3 1 t\n", "CAND: in 1 of its 1 queries a document has a higher score than one at an earlier rank: query q1 \"question 1\" has a at rank 1 "},
		"found nothing": {questions(2), "q1 Q0 none 1 0 none\nq2 Q0 b 1 1 t\n", "holds 3 documents of 2 queries"},
		"an empty list": {questions(2), `{"q1": [], "q2": [{"id": "b"}]}`, "holds 3 documents of 2 queries"},
		"two texts":     {questions(2), strings.Replace(two, "text of a", "cut anew", 1), "gate: documents with another text in another run: 1, a; a grade counts for the ID, whatever the text, so give a passage that was cut anew an ID of its own\ngate: cannot tell: "},
	} {
		f := files(t, map[string]string{"baseline": two, "candidate": c.candidate, "queries": c.queries})
		if c.queries == "" {
			f["queries"] = ""
		}
		if _, _, summary, _ := withPage(t, f); !strings.Contains(strings.ReplaceAll(summary, f["candidate"], "CAND"), c.want) || strings.Contains(summary, "gate hint: ") != (name == "no result") {
			t.Errorf("%s: want %q in\n%s", name, c.want, summary)
		}
	}
	none := files(t, map[string]string{"queries": questions(2), "run": results(2, func(int) string { return "" })})
	if code, _, summary, _ := withPage(t, map[string]string{"queries": none["queries"], "baseline": none["run"], "candidate": none["run"]}); code != 1 || !strings.Contains(summary, " holds a document for any query\n") {
		t.Errorf("two runs that found nothing: exit %d\n%s", code, summary)
	}
}

// Flags that need judgements say that they count for nothing yet, and the page is there.
func TestFlagsThatNeedJudgements(t *testing.T) {
	f := files(t, map[string]string{"queries": questions(2), "baseline": results(2, func(int) string { return "a" }), "candidate": results(2, func(int) string { return "b" }), "must": "q1\n", "groups": "q1\tg\n"})
	const line = "gate: -groups, -must and every -baseline after the first count only once there are judgements, with -qrels\ngate: cannot tell: nobody has judged a document yet; PAGE holds 4 documents of 2 queries"
	for _, extra := range [][]string{{"-must", f["must"]}, {"-groups", f["groups"]}, {"-baseline", f["baseline"]}, nil} {
		if code, _, summary, s := withPage(t, f, extra...); code != 3 || strings.HasPrefix(summary, line) != (extra != nil) || len(s.Questions) != 2 {
			t.Errorf("%v: exit %d, %d queries\n%s", extra, code, len(s.Questions), summary)
		}
	}
}

// The page gives 0 and 1, so with qrels of higher grades it says that a good document
// counts for less, and so does the summary. It does not where the qrels have no such
// grade, where nothing is to be judged, and with Recall.
func TestPageSaysThatTheQrelsHaveHigherGrades(t *testing.T) {
	old := results(20, func(q int) string { return fmt.Sprintf("good%d old", q) })
	f := files(t, map[string]string{"queries": questions(20), "baseline": old, "candidate": results(20, func(q int) string { return fmt.Sprintf("new good%d", q) }), "same": old})
	for _, c := range []struct {
		grade, candidate string
		extra            []string
		says             bool
	}{{"3", "candidate", nil, true}, {"1", "candidate", nil, false}, {"3", "same", nil, false}, {"3", "candidate", []string{"-metric", "recall@2"}, false}} {
		var qrels strings.Builder
		for q := 1; q <= 20; q++ {
			fmt.Fprintf(&qrels, "q%[1]d 0 good%[1]d %[2]s\nq%[1]d 0 old 0\n", q, c.grade)
		}
		g := map[string]string{"queries": f["queries"], "baseline": f["baseline"], "candidate": f[c.candidate], "qrels": files(t, map[string]string{"q": qrels.String()})["q"]}
		_, _, summary, s := withPage(t, g, c.extra...)
		if says := strings.Contains(s.Note, "the highest in your qrels is 3, "); says != c.says || (s.Note != "") != c.says || c.says != strings.Contains(summary, "gate: "+s.Note+"\n") {
			t.Errorf("%+v: the page says %q\n%s", c, s.Note, summary)
		}
		if _, _, summary := gateRun(t, g, c.extra...); strings.Contains(summary, "this page") {
			t.Errorf("%+v: a line on the page where none is written\n%s", c, summary)
		}
		if (len(s.Questions) == 0) != (c.candidate == "same") {
			t.Errorf("%+v: %d queries on the page", c, len(s.Questions))
		}
	}
}

// Where the last line says to treat the candidate as failed, the page does not ask for
// more queries: of 20 judged ones 3 fall from place 1 to 3, and 5 have no judgement.
func TestPageOfACandidateToTreatAsFailed(t *testing.T) {
	f := files(t, map[string]string{"queries": questions(25), "baseline": results(25, func(int) string { return "good bad worse" }), "candidate": results(25, func(q int) string {
		if q <= 3 {
			return "bad worse good"
		}
		return "good bad worse"
	})})
	var qrels strings.Builder
	for q := 1; q <= 20; q++ {
		fmt.Fprintf(&qrels, "q%[1]d 0 good 1\nq%[1]d 0 bad 0\nq%[1]d 0 worse 0\n", q)
	}
	f["qrels"] = files(t, map[string]string{"q": qrels.String()})["q"]
	if code, _, summary, s := withPage(t, f); code != 3 || !strings.HasSuffix(summary, ", so treat this as a failure\n") || len(s.Questions) != 0 {
		t.Errorf("exit %d, %d queries on the page\n%s", code, len(s.Questions), summary)
	}
}

// A text that holds a script's end, HTML and the page's own placeholder stays data: the
// page has the same tags as one of harmless texts.
func TestTextsOnThePageAreData(t *testing.T) {
	tags := func(text string) int {
		path := filepath.Join(t.TempDir(), "judge.html")
		if err := newSheet([]unseen{{QID: "q1", Query: text, Document: text, Text: text}}, eval.Qrels{"q0": {text: 1}}).write(path); err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return bytes.Count(b, []byte("<"))
	}
	if got, want := tags("</script><!--<script>alert(1)</script><img src=x onerror=alert(1)> DATA"), tags("x"); got != want {
		t.Errorf("%d tags, want %d", got, want)
	}
}

// -judge takes a new name, an empty file or a page of before, and no other file, which
// stays as it was (D142).
func TestPageOverAFile(t *testing.T) {
	f := files(t, map[string]string{"queries": questions(1), "baseline": results(1, func(int) string { return "a" }), "candidate": results(1, func(int) string { return "b" }), "empty": "", "page": judgeHTML, "qrels.json": `{"q1": {"a": 1}}`})
	for name, want := range map[string]int{"empty": 3, "page": 3, "qrels.json": 1} {
		var stdout, stderr bytes.Buffer
		code := gate([]string{"-queries", f["queries"], "-baseline", f["baseline"], "-candidate", f["candidate"], "-judge", f[name]}, &stdout, &stderr)
		b, err := os.ReadFile(f[name])
		if err != nil {
			t.Fatal(err)
		}
		if code != want || (string(b) == `{"q1": {"a": 1}}`) != (want == 1) || strings.Contains(stderr.String(), f[name]+" would write the page over a file that is no page; ") != (want == 1) {
			t.Errorf("%s: exit %d, want %d\n%s\n%.60s", name, code, want, stderr.String(), b)
		}
	}
}
