// Package eval reads qrels and run files, TREC's or JSON, writes TREC run files
// and computes nDCG@k and Recall@k exactly as trec_eval does with -c.
package eval

import (
	"bufio"
	"bytes"
	"cmp"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
)

// Hit is one retrieved document and its score.
type Hit struct {
	DocID string
	Score float64
}

// Run maps a query ID to the documents retrieved for it, in any order.
type Run map[string][]Hit

// bom is the UTF-8 byte order mark, which Windows PowerShell and Excel's
// CSV UTF-8 write at the start of a file.
const bom = "\ufeff"

// SkipBOM returns r past a leading UTF-8 byte order mark, which would
// otherwise join the first line's first field.
func SkipBOM(r io.Reader) io.Reader {
	br := bufio.NewReader(r)
	if b, err := br.Peek(len(bom)); err == nil && string(b) == bom {
		_, _ = br.Discard(len(bom)) //nolint:errcheck // Peek has buffered the bytes
	}
	return br
}

// joinedBOM is the error of line n of a file of kind, a run or qrels, whose
// first field starts with a byte order mark, as where two files that each
// start with one are joined: the mark would join the query ID.
func joinedBOM(kind string, n int) error {
	return fmt.Errorf("%s line %d: a UTF-8 byte order mark starts the line, as where two files that each start with one are joined", kind, n)
}

// otherForm returns the error of a file of kind, a run or qrels, that is JSON
// or CSV by head, its first bytes, or nil if they are neither's. It is asked
// only of a file that is no JSON object and whose first line does not parse,
// since an ID may start with a bracket or hold commas.
func otherForm(kind string, head []byte) error {
	const space = " \t\r\n"
	head = bytes.Trim(head, space)
	line, _, _ := bytes.Cut(head, []byte("\n"))
	form := ""
	if cells := bytes.Count(line, []byte(",")) + 1; cells >= 3 && cells >= len(bytes.Fields(line)) {
		form = "CSV"
	}
	for start, next := range map[string]string{"{": "\"}", "[": "\"[{]"} {
		if rest, ok := bytes.CutPrefix(head, []byte(start)); ok {
			if rest = bytes.TrimLeft(rest, space); len(rest) == 0 || strings.IndexByte(next, rest[0]) >= 0 {
				form = "JSON"
			}
		}
	}
	switch form {
	case "":
		return nil
	case "JSON":
		return fmt.Errorf("the %s file is JSON of another form; write it as %s", kind, jsonForm[kind])
	}
	columns := "query ID, Q0, document ID, rank, score and tag"
	if kind == "qrels" {
		columns = "query ID, 0, document ID and grade"
	}
	return fmt.Errorf("the %s file is %s; write it as a TREC %s file, a line of %s for each document, as https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#convert-a-json-or-csv-file shows", kind, form, kind, columns)
}

// wrongFields is the error of line n of a TREC file of kind that has got fields
// in place of want.
func wrongFields(kind string, n, want, got int) error {
	spaces := ""
	if got > want {
		spaces = fmt.Sprintf("; if an ID holds a space, write the file as JSON, which takes any ID: %s", jsonForm[kind])
	}
	return fmt.Errorf("%s line %d: want %d fields, got %d%s", kind, n, want, got, spaces)
}

// parseScore reads a score. trec_eval compares a NaN as neither above nor below
// any score, so its order is not well defined.
func parseScore(text string) (float64, error) {
	score, err := strconv.ParseFloat(text, 64)
	if err != nil {
		return 0, fmt.Errorf("the score %q cannot be read as a number; write a point before the decimals and nothing between the digits, as in 1234.5", text)
	}
	if math.IsNaN(score) || math.IsInf(score, 0) {
		return 0, fmt.Errorf("score %s is not finite", text)
	}
	return score, nil
}

// ReadRun parses a TREC run file: "qid Q0 docid rank score tag" per line.
// The rank column is ignored, as trec_eval ignores it. A document listed
// twice for the same query is an error, as it is in trec_eval; so is a
// score that is not finite. The error is that of the first such line, or, for
// a file in CSV or in JSON of another form, one that names the form. A file
// that holds a JSON object, {"q1": {"d1": 0.9}}, reads as the run it gives.
func ReadRun(r io.Reader) (Run, error) {
	return ReadRunEach(r, func(Queries) {}, func(string, string, float64) {}, func(string, string, string, int) {})
}

// ReadRunEach is ReadRun that also calls each with the query ID, the rank
// column and the score of every line it reads, in file order, so that the
// ranks can be checked in the same pass, as from a pipe. For the answer of
// Elasticsearch or OpenSearch to an _msearch it calls sent with the queries that
// were saved with it, and for a JSON run with the texts of its documents passage with
// each of them and its place in the query's list, from 0.
func ReadRunEach(r io.Reader, sent func(Queries), each func(qid, rank string, score float64), passage func(qid, doc, text string, place int)) (_ Run, err error) {
	// lines holds the line of each hit of run, to name the line of a document
	// listed twice, which is found once the lines are read: a set of every
	// query's documents would take more memory than the run.
	run, lines := Run{}, map[string][]int{}
	var f []string
	qid := ""
	br := bufio.NewReader(SkipBOM(r))
	head, _ := br.Peek(512) //nolint:errcheck // a short file gives what it holds, and the scan meets its error
	head = bytes.Clone(head)
	if jsonObject.Match(head) {
		return readJSONRun(br, sent, each, passage)
	}
	defer func() {
		if err != nil && len(run) == 0 {
			err = cmp.Or(otherForm("run", head), err)
		}
	}()
	sc := bufio.NewScanner(br)
	for n := 1; sc.Scan(); n++ {
		f = slices.AppendSeq(f[:0], strings.FieldsSeq(sc.Text()))
		if len(f) == 0 {
			continue
		}
		if len(f) != 6 {
			return nil, cmp.Or(listedTwice(run, lines), wrongFields("run", n, 6, len(f)))
		}
		if strings.HasPrefix(f[0], bom) {
			return nil, cmp.Or(listedTwice(run, lines), joinedBOM("run", n))
		}
		score, err := parseScore(f[4])
		if err != nil {
			return nil, cmp.Or(listedTwice(run, lines), fmt.Errorf("run line %d: %w", n, err))
		}
		// Copies of the IDs, so that the run does not hold the whole line.
		if f[0] != qid {
			qid = strings.Clone(f[0])
		}
		run[qid] = append(run[qid], Hit{DocID: strings.Clone(f[2]), Score: score})
		lines[qid] = append(lines[qid], n)
		each(qid, f[3], score)
	}
	if err := cmp.Or(listedTwice(run, lines), sc.Err()); err != nil {
		return nil, err
	}
	return run, nil
}

// listedTwice returns the error of the first line that lists a document its
// query lists on an earlier line, or nil if there is none.
func listedTwice(run Run, lines map[string][]int) error {
	var err error
	first := 0
	var order []int
	for qid, hits := range run {
		// The hits of the query by document, and in each document by line.
		order = order[:0]
		for i := range hits {
			order = append(order, i)
		}
		slices.SortFunc(order, func(a, b int) int { return cmp.Or(strings.Compare(hits[a].DocID, hits[b].DocID), a-b) })
		for i := 1; i < len(order); i++ {
			h, n := hits[order[i]], lines[qid][order[i]]
			if h.DocID == hits[order[i-1]].DocID && (first == 0 || n < first) {
				first, err = n, fmt.Errorf("run line %d: document %s listed twice for query %s", n, h.DocID, qid)
			}
		}
	}
	return err
}

// beirHeader is the first line of a BEIR dataset's qrels.
const beirHeader = "query-id\tcorpus-id\tscore"

// ReadQrels parses a TREC qrels file: "qid iteration docid grade" per line,
// as trec_eval reads it. The iteration column is ignored. A file whose first
// line is BEIR's header, "query-id", "corpus-id" and "score" separated by
// tabs, holds BEIR's qrels, "qid docid grade" per line after it, read as
// TREC qrels with iteration 0. A file that holds a JSON object, {"q1": {"d1":
// 1}}, reads as the qrels it gives. A document judged twice for the same query is
// an error, and so is a file in CSV or in JSON of another form, which the error
// names.
func ReadQrels(r io.Reader) (_ Qrels, err error) {
	q := Qrels{}
	br := bufio.NewReader(SkipBOM(r))
	head, _ := br.Peek(512) //nolint:errcheck // a short file gives what it holds, and the scan meets its error
	head = bytes.Clone(head)
	if jsonObject.Match(head) {
		return readJSONQrels(br)
	}
	defer func() {
		if err != nil && len(q) == 0 {
			err = cmp.Or(otherForm("qrels", head), err)
		}
	}()
	sc := bufio.NewScanner(br)
	want := 4
	for n := 1; sc.Scan(); n++ {
		if n == 1 && sc.Text() == beirHeader {
			want = 3
			continue
		}
		f := strings.Fields(sc.Text())
		if len(f) == 0 {
			continue
		}
		if len(f) != want {
			return nil, wrongFields("qrels", n, want, len(f))
		}
		if strings.HasPrefix(f[0], bom) {
			return nil, joinedBOM("qrels", n)
		}
		qid, doc := f[0], f[want-2]
		grade, err := strconv.Atoi(f[want-1])
		if err != nil {
			return nil, fmt.Errorf("qrels line %d: the grade %q cannot be read as a whole number", n, f[want-1])
		}
		if q[qid] == nil {
			q[qid] = map[string]int{}
		}
		if _, dup := q[qid][doc]; dup {
			return nil, fmt.Errorf("qrels line %d: document %s judged twice for query %s", n, doc, qid)
		}
		q[qid][doc] = grade
	}
	return q, sc.Err()
}

// WriteRun writes the hits of one query in the given order, ranked from 1,
// with scores printed to six decimals as Anserini and Pyserini print them.
func WriteRun(w io.Writer, qid string, hits []Hit, tag string) error {
	for i, h := range hits {
		if _, err := fmt.Fprintf(w, "%s Q0 %s %d %f %s\n", qid, h.DocID, i+1, h.Score, tag); err != nil {
			return err
		}
	}
	return nil
}

// Printed is score as WriteRun prints it and ReadRun reads it back.
func Printed(score float64) float64 {
	v, err := strconv.ParseFloat(fmt.Sprintf("%f", score), 64)
	if err != nil {
		panic(err) // %f of a float64 always parses
	}
	return v
}

// RunQueries runs search on every query in ID order and writes the top k
// hits of each as a TREC run. A hit whose document ID equals the query ID
// is left out after retrieval, as Pyserini's --remove-query does, so a query
// whose own document is among its top k gets k−1 lines. It returns the
// number of queries whose hits held their own document.
func RunQueries(w io.Writer, search func(query string, k int) ([]Hit, error), queries map[string]string, k int, tag string) (int, error) {
	return runQueries(w, search, queries, k, tag, false)
}

// RunQueriesKeepingSelf is RunQueries without leaving out the query's own
// document, as Pyserini runs without --remove-query; it returns 0.
func RunQueriesKeepingSelf(w io.Writer, search func(query string, k int) ([]Hit, error), queries map[string]string, k int, tag string) (int, error) {
	return runQueries(w, search, queries, k, tag, true)
}

// CheckSelf returns an error naming the queries whose own document, the one
// whose ID is the query's, qrels judge relevant: RunQueries would leave it
// out and lower their scores without a word, so their run must keep it.
func CheckSelf(qrels Qrels) error {
	var qids []string
	for qid, judged := range qrels {
		if judged[qid] > 0 {
			qids = append(qids, qid)
		}
	}
	if len(qids) == 0 {
		return nil
	}
	slices.Sort(qids)
	names := strings.Join(qids[:min(5, len(qids))], ", ")
	if len(qids) > 5 {
		names += fmt.Sprintf(" and %d more", len(qids)-5)
	}
	return fmt.Errorf("the qrels judge relevant to %d queries the document whose ID is the query's, which the run leaves out: %s; give -keep-self to keep it", len(qids), names)
}

func runQueries(w io.Writer, search func(query string, k int) ([]Hit, error), queries map[string]string, k int, tag string, keepSelf bool) (int, error) {
	left := 0
	for _, qid := range slices.Sorted(maps.Keys(queries)) {
		hits, err := search(queries[qid], k)
		if err != nil {
			return left, fmt.Errorf("query %s: %w", qid, err)
		}
		if n := len(hits); !keepSelf {
			hits = slices.DeleteFunc(hits, func(h Hit) bool { return h.DocID == qid })
			if len(hits) < n {
				left++
			}
		}
		if err := WriteRun(w, qid, hits, tag); err != nil {
			return left, err
		}
	}
	return left, nil
}
