package eval

import (
	"bytes"
	"cmp"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// jsonForm is the JSON that the reader of each kind of file takes.
var jsonForm = map[string]string{
	"run":     `{"q1": {"d1": 0.9}}, with a score for each document of a query, or {"q1": [{"id": "d1", "text": "text of the document"}]}, the best first`,
	"qrels":   `{"q1": {"d1": 1}}, with a grade for each document of a query`,
	"queries": `{"q1": "text of the query"}`,
}

// jsonObject matches the start of a JSON object, up to the colon after its
// first name. A query ID of a TREC file may start with a brace too.
var jsonObject = regexp.MustCompile(`^\s*\{\s*("(\\.|[^"\\])*"\s*:|\})`)

// members calls each with every name of the JSON object that dec reads next, in
// file order, and each reads the value. A name given twice is an error, as dec
// reports it. kind is the file's.
func members(dec *jsontext.Decoder, kind string, each func(name string) error) error {
	t, err := dec.ReadToken()
	if err != nil {
		return err
	}
	if t.Kind() != '{' {
		return fmt.Errorf("the %s file is JSON of another form, with %s at %q; write it as %s", kind, t, dec.StackPointer(), jsonForm[kind])
	}
	for dec.PeekKind() != '}' {
		if t, err = dec.ReadToken(); err != nil {
			return err
		}
		if err := each(t.String()); err != nil {
			return err
		}
	}
	_, err = dec.ReadToken()
	return err
}

// readObject is members for the one JSON value that r holds, whose names are
// query IDs.
func readObject(r io.Reader, kind string, each func(dec *jsontext.Decoder, name string) error) error {
	dec := jsontext.NewDecoder(r)
	if err := members(dec, kind, func(name string) error {
		if strings.HasPrefix(name, bom) {
			return fmt.Errorf("the %s file has a query ID that starts with a UTF-8 byte order mark, %q, as where the IDs are from a file that starts with one", kind, name)
		}
		return each(dec, name)
	}); err != nil {
		return err
	}
	if _, err := dec.ReadToken(); !errors.Is(err, io.EOF) {
		return cmp.Or(err, fmt.Errorf("the %s file holds a second JSON value after the first", kind))
	}
	return nil
}

// failure is the error of Elasticsearch or OpenSearch for a search or for a
// whole _msearch.
type failure struct {
	Reason    string `json:"reason"`
	RootCause []struct {
		Reason string `json:"reason"`
	} `json:"root_cause"`
}

// reason is the engine's first root cause, or what it says beside it, in one
// line.
func (f failure) reason() string {
	reason := f.Reason
	if len(f.RootCause) > 0 {
		reason = f.RootCause[0].Reason
	}
	return strings.Join(strings.Fields(reason), " ")
}

// answer is one search's part of the answer to an _msearch. Both engines always
// send timed_out and _shards. OpenSearch does not count a shard that is not
// assigned as failed. In both a skipped one is successful too (D114).
// Clusters is there for a search over several clusters, which leaves out one
// that is not reached.
type answer struct {
	Error    *failure `json:"error"`
	TimedOut *bool    `json:"timed_out"`
	Shards   struct {
		Total      *int `json:"total"`
		Successful int  `json:"successful"`
		Failed     int  `json:"failed"`
	} `json:"_shards"`
	Clusters struct {
		Skipped int `json:"skipped"`
		Partial int `json:"partial"`
		Failed  int `json:"failed"`
	} `json:"_clusters"`
	Hits *struct {
		Hits []struct {
			ID    jsontext.Value `json:"_id"`
			Score jsontext.Value `json:"_score"`
		} `json:"hits"`
	} `json:"hits"`
}

// failed returns the error of a search that failed, or that found only a part
// of its results, which the engine sends without an error.
func (a answer) failed(qid string) error {
	switch {
	case a.Error != nil:
		return fmt.Errorf("query %s failed: %s", qid, a.Error.reason())
	case a.TimedOut == nil || a.Shards.Total == nil:
		return fmt.Errorf("the answer for query %s lacks timed_out or the total of _shards, which say whether it is whole: save it without a filter", qid)
	case *a.TimedOut || a.Shards.Failed > 0 || a.Shards.Successful < *a.Shards.Total:
		return fmt.Errorf("query %s has only a part of its results, as it timed out or not every shard answered: send it again once they all do", qid)
	case a.Clusters.Skipped+a.Clusters.Partial+a.Clusters.Failed > 0:
		return fmt.Errorf("query %s has only a part of its results, as a cluster was skipped or failed: send it again", qid)
	case a.Hits == nil:
		return fmt.Errorf("the answer for query %s has no hits", qid)
	}
	return nil
}

// readJSONRun reads a run of jsonForm, whose lists give the scores 0, -1, -2 and call
// passage with each document, its text and its place from 0, or the answer to an
// _msearch, which holds
// the queries that were sent, by their IDs and in that order, as the member
// "queries". It calls sent with these. A query with no documents is in the run
// without a hit. The hits of an engine are what the user saw: where one has a higher
// score than one before it, as with sort, each of the file gets minus its place as its
// score (D135). It calls each as ReadRunEach does, once the file is read, with the place
// in the file as the rank, written 1. as no tool writes a rank: it is no integer, which
// leaves the order of the lines to the file, and the names of an object have no order.
func readJSONRun(r io.Reader, sent func(Queries), each func(qid, rank string, score float64), passage func(qid, doc, text string, place int)) (Run, error) {
	run := Run{}
	add := func(qid, doc, score string) error {
		v, err := parseScore(score)
		if err != nil {
			return fmt.Errorf("query %s, document %s: %w", qid, doc, err)
		}
		run[qid] = append(run[qid], Hit{DocID: doc, Score: v})
		return nil
	}
	finish := func() (Run, error) {
		for qid, hits := range run {
			for i, h := range hits {
				each(qid, fmt.Sprintf("%d.", i+1), h.Score)
			}
		}
		return run, nil
	}
	var text error // of the first score that is a text, as in the queries of an _msearch under another name
	documents := func(dec *jsontext.Decoder, qid string) error {
		run[qid] = []Hit{}
		if dec.PeekKind() == '[' {
			var passages []struct {
				ID    *string        `json:"id"`
				Text  string         `json:"text"`
				Score jsontext.Value `json:"score"`
			}
			err := json.UnmarshalDecode(dec, &passages)
			listed := map[string]bool{}
			for i, p := range passages {
				switch {
				case err != nil:
				case p.ID == nil:
					err = fmt.Errorf("document %d has no \"id\"", i+1)
				case listed[*p.ID]:
					err = fmt.Errorf("document %s listed twice", *p.ID)
				default:
					listed[*p.ID] = true
					passage(qid, *p.ID, p.Text, i)
					err = add(qid, *p.ID, strconv.Itoa(-i))
				}
			}
			if err != nil {
				return fmt.Errorf("query %s: %w; write the run file as %s", qid, err, jsonForm["run"])
			}
			// The scores of a reranker beside the order of the first search. A reranker of the
			// first documents alone leaves one break in a list (D142).
			var rises, falls, rise, fall int
			for i := 1; i < len(passages); i++ {
				before, errBefore := strconv.ParseFloat(string(passages[i-1].Score), 64)
				score, errScore := strconv.ParseFloat(string(passages[i].Score), 64)
				switch {
				case errBefore != nil || errScore != nil: // no score, null or a text
				case score > before:
					rises, rise = rises+1, i
				case score < before:
					falls, fall = falls+1, i
				}
			}
			if breaks := min(rises, falls); breaks > 1 || breaks == 1 && len(passages) < 10 {
				return fmt.Errorf("query %s: the scores of the list rise at document %s and fall at %s, so the list has another order than its scores; write the documents in the order that users see, and if that is the one of the list, leave \"score\" out", qid, *passages[rise].ID, *passages[fall].ID)
			}
			return nil
		}
		return members(dec, "run", func(doc string) error {
			t, err := dec.ReadToken()
			if err != nil {
				return err
			}
			if err = add(qid, doc, t.String()); t.Kind() == '"' {
				text, err = cmp.Or(text, err), nil
			}
			return err
		})
	}
	var answers []answer
	var asked jsontext.Value // the queries of an _msearch, or the documents of a query with the ID "queries"
	if err := readObject(r, "run", func(dec *jsontext.Decoder, qid string) error {
		switch kind := dec.PeekKind(); {
		case qid == "took" && kind == '0':
			return dec.SkipValue()
		case qid == "error" && kind == '{': // an _msearch refused as a whole, or a query of this ID
			value, err := dec.ReadValue()
			if err != nil {
				return err
			}
			var f failure
			if json.Unmarshal(value, &f) == nil && f.reason() != "" {
				return fmt.Errorf("the run file is the answer to an _msearch that failed: %s", f.reason())
			}
			dec = jsontext.NewDecoder(bytes.NewReader(value))
		case qid == "queries":
			value, err := dec.ReadValue()
			asked = value.Clone()
			return err
		case qid == "responses" && kind == '[':
			return json.UnmarshalDecode(dec, &answers)
		}
		return documents(dec, qid)
	}); err != nil {
		return nil, cmp.Or(text, err)
	}
	if answers == nil {
		if asked != nil {
			if err := documents(jsontext.NewDecoder(bytes.NewReader(asked)), "queries"); err != nil {
				return nil, cmp.Or(text, err)
			}
		}
		if text != nil {
			return nil, text
		}
		return finish()
	}
	if asked == nil {
		return nil, errors.New("the run file is the answer to an _msearch, which names no query; record it again with a script that saves the queries that it sends, in their order, {\"queries\": {\"q1\": \"text of the query\"}, \"responses\": [...]}, in Python json.dump({\"queries\": queries, **answer}, f); do not add them to this answer, since the list may have changed after it")
	}
	queries, err := ReadQueries(bytes.NewReader(asked))
	if err = cmp.Or(text, err); err != nil {
		return nil, err
	}
	if len(answers) != len(queries.IDs) {
		return nil, fmt.Errorf("the run file answers %d searches and holds %d queries; save the queries that were sent with it, in their order", len(answers), len(queries.IDs))
	}
	for i, a := range answers {
		qid := queries.IDs[i]
		if err := a.failed(qid); err != nil {
			return nil, err
		}
		run[qid] = []Hit{}
		listed := map[string]bool{}
		for _, h := range a.Hits.Hits {
			var id string
			if h.ID.Kind() != '"' || json.Unmarshal(h.ID, &id) != nil {
				return nil, fmt.Errorf("query %s has a document whose _id is %s; write it as text, as the engine does, such as \"_id\": \"4983\"", qid, cmp.Or(string(h.ID), "missing"))
			}
			if listed[id] {
				return nil, fmt.Errorf("document %s listed twice for query %s", id, qid)
			}
			listed[id] = true
			if h.Score.Kind() == 'n' {
				return nil, fmt.Errorf("query %s, document %s: the score is null, as with sort by a field alone; add \"track_scores\": true to each search and send them again", qid, id)
			}
			if err := add(qid, id, string(h.Score)); err != nil {
				return nil, err
			}
		}
		if !slices.IsSortedFunc(run[qid], func(a, b Hit) int { return cmp.Compare(b.Score, a.Score) }) {
			queries.ByHits++
		}
	}
	if queries.ByHits > 0 {
		for _, hits := range run {
			for i := range hits {
				hits[i].Score = float64(-i)
			}
		}
	}
	sent(queries)
	return finish()
}

// readJSONQrels reads qrels of jsonForm. A query with no documents is left out,
// as it has no line in a TREC file.
func readJSONQrels(r io.Reader) (Qrels, error) {
	q := Qrels{}
	err := readObject(r, "qrels", func(dec *jsontext.Decoder, qid string) error {
		return members(dec, "qrels", func(doc string) error {
			t, err := dec.ReadToken()
			if err != nil {
				return err
			}
			grade, err := strconv.Atoi(t.String())
			if err != nil {
				return fmt.Errorf("query %s, document %s: the grade %q cannot be read as a whole number", qid, doc, t)
			}
			if q[qid] == nil {
				q[qid] = map[string]int{}
			}
			q[qid][doc] = grade
			return nil
		})
	})
	if err != nil {
		return nil, err
	}
	return q, nil
}

// Queries holds the text of queries by ID, and the IDs in the file's order. ByHits
// is the number of queries of an _msearch with a hit that has a higher score than one
// before it: with one such query the run has the order of the hits.
type Queries struct {
	IDs    []string
	Text   map[string]string
	ByHits int
}

// ReadQueries reads the queries of a JSON object, the text of each by its ID.
func ReadQueries(r io.Reader) (Queries, error) {
	q := Queries{Text: map[string]string{}}
	err := readObject(SkipBOM(r), "queries", func(dec *jsontext.Decoder, qid string) error {
		t, err := dec.ReadToken()
		if err != nil {
			return err
		}
		if t.Kind() != '"' {
			return fmt.Errorf("query %s has no text; write the file as %s", qid, jsonForm["queries"])
		}
		q.IDs, q.Text[qid] = append(q.IDs, qid), t.String()
		return nil
	})
	return q, err
}
