package main

import (
	"cmp"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// firstLook is how many documents of to_judge a team judges before it gates again:
// they settle about half of the better candidates at 100 queries (D100).
const firstLook = 300

// judgeHTML is the page of -judge. DATA in it is the place of a sheet.
//
//go:embed judge.html
var judgeHTML string

// sheet is what the page of -judge holds: the questions with the documents to judge,
// and the qrels so far, to which the page adds the grades. Name is a hash of the
// questions, the documents and the qrels, under which a browser keeps the grades. Note is a line for the
// person who judges, where the qrels have grades above 1. Nothing in the sheet says
// which run found a document, or where.
type sheet struct {
	Name      string     `json:"name"`
	Note      string     `json:"note,omitempty"`
	Questions []question `json:"questions"`
	Qrels     eval.Qrels `json:"qrels"`
}

type question struct {
	ID        string    `json:"id"`
	Text      string    `json:"text"`
	Documents []passage `json:"documents"`
}

type passage struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

// newSheet returns the sheet of the documents of list, each query's together. The
// queries, and the documents of each, stand in the order of their hashes, so that the
// order says nothing of the runs, the first queries are a sample of all, and the same
// runs give the same page (D126).
func newSheet(list []unseen, qrels eval.Qrels) sheet {
	hash := func(parts ...string) string {
		return fmt.Sprintf("%x", sha256.Sum256([]byte(strings.Join(parts, "\x00"))))
	}
	byID := map[string]*question{}
	for _, u := range list {
		if byID[u.QID] == nil {
			byID[u.QID] = &question{ID: u.QID, Text: u.Query}
		}
		byID[u.QID].Documents = append(byID[u.QID].Documents, passage{u.Document, u.Text})
	}
	s, all := sheet{Questions: []question{}, Qrels: qrels}, []string{}
	for _, qid := range slices.SortedFunc(maps.Keys(byID), func(a, b string) int { return cmp.Compare(hash(a), hash(b)) }) {
		q := byID[qid]
		slices.SortFunc(q.Documents, func(a, b passage) int { return cmp.Compare(hash(qid, a.ID), hash(qid, b.ID)) })
		s.Questions, all = append(s.Questions, *q), append(all, q.ID, q.Text)
		for _, d := range q.Documents {
			all = append(all, d.ID, d.Text)
		}
	}
	s.Name = hash(append(all, fmt.Sprint(qrels))...) // which prints the maps in the order of their keys
	return s
}

// write writes the page to path.
func (s sheet) write(path string) error {
	b, err := json.Marshal(s) // with < and > escaped, so that no text ends the page's script
	if err != nil {
		return err
	}
	return os.WriteFile(path, []byte(strings.Replace(judgeHTML, "DATA", string(b), 1)), 0o644)
}

// where says what the page at path holds, if it was asked for, for the end of the last
// line.
func (s sheet) where(path string) string {
	n := 0
	for _, q := range s.Questions {
		n += len(q.Documents)
	}
	if n == 0 || path == "" {
		return ""
	}
	return fmt.Sprintf("; %s holds %d documents of %d queries to judge, in a browser", path, n, len(s.Questions))
}

// sources are the texts that the files give: of the queries, each with the file that
// gave it, and of the first k documents of each query, the last file's where two differ.
// changed has the documents for which they do.
type sources struct {
	k       int
	texts   map[string]string
	from    map[string]string
	docs    map[string]map[string]string
	changed []string
}

func newSources(k int) *sources {
	return &sources{k: k, texts: map[string]string{}, from: map[string]string{}, docs: map[string]map[string]string{}}
}

// learn takes the texts of the queries in the file at path. For a query that counts,
// a text that another file has otherwise changed after a run was recorded, or the
// search rewrote it (D115).
func (s *sources) learn(path string, queries eval.Queries, counts func(qid string) bool) error {
	for _, qid := range queries.IDs {
		text := queries.Text[qid]
		if old, ok := s.texts[qid]; ok && old != text && counts(qid) {
			return fmt.Errorf("query %s is %q in %s and %q in %s: its text changed after one of the two was written; record each run that has the old text again, or, if the candidate rewrites queries, save the text that the user typed in both", qid, old, s.from[qid], text, path)
		}
		s.texts[qid], s.from[qid] = text, path
	}
	return nil
}

// passage takes the text of the document at place, from 0, of a run that holds texts.
func (s *sources) passage(qid, doc, text string, place int) {
	if place >= s.k {
		return
	}
	if s.docs[qid] == nil {
		s.docs[qid] = map[string]string{}
	}
	if old, ok := s.docs[qid][doc]; ok && old != text && !slices.Contains(s.changed, doc) {
		s.changed = append(s.changed, doc)
	}
	s.docs[qid][doc] = text
}

// say adds the texts of the documents to list.
func (s *sources) say(list []unseen) []unseen {
	for i, u := range list {
		list[i].Text = s.docs[u.QID][u.Document]
	}
	return list
}

// note is the line on documents whose text is not the same in all files. A grade goes
// to the ID, so it would be that of another text, as where chunks were cut anew and
// numbered as before.
func (s *sources) note() string {
	if len(s.changed) == 0 {
		return ""
	}
	return fmt.Sprintf("documents with another text in another run: %d, %s; a grade counts for the ID, whatever the text, so give a passage that was cut anew an ID of its own", len(s.changed), listed(s.changed, 5))
}

// firstRound is the report where nobody has judged anything: the documents that the
// two runs hold in the top k of each query that has a text, all of them to judge (D126).
func firstRound(basePath, candPath, queriesPath string, opt options) (report, error) {
	src := newSources(opt.k)
	opt.texts = src.texts
	all := func(string) bool { return true }
	if queriesPath != "" {
		queries, err := read(queriesPath, eval.ReadQueries)
		if err = cmp.Or(err, src.learn(queriesPath, queries, all)); err != nil {
			return report{}, err
		}
	}
	runs, paths, hints := []eval.Run{}, []string{basePath, candPath}, []string{}
	for _, path := range paths {
		run, queries, _, err := readRun(path, nil, opt, src.passage)
		if err = cmp.Or(err, src.learn(path, queries, all)); err != nil {
			return report{}, err
		}
		if queries.ByHits > 0 {
			hints = append(hints, byHits(path, queries))
		}
		runs = append(runs, run)
	}
	if len(src.texts) == 0 {
		return report{}, errors.New("-judge shows each question beside its documents, so give the texts with -queries, {\"q1\": \"text of the query\"}")
	}
	qids, tops := slices.Sorted(maps.Keys(src.texts)), []eval.Run{{}, {}}
	for i, run := range runs {
		if lacks := missing(src.texts, run); len(lacks) > 0 {
			wayOut := "run the search on them"
			if others := missing(run, src.texts); len(others) > 0 {
				wayOut = fmt.Sprintf("it holds others, such as %s where the queries have %s; write the same IDs in every file, or run the search on those that it lacks", others[0], lacks[0])
			}
			return report{}, fmt.Errorf("%s lacks %d of the %d queries: %s; %s; only for a query that it was run on and found nothing for, write \"%[6]s\": [], or the line \"%[6]s Q0 none 1 0 none\"", paths[i], len(lacks), len(qids), opt.queries(lacks), wayOut, lacks[0])
		}
		found := 0
		for _, qid := range qids {
			tops[i][qid] = topOf(run[qid], opt.k)
			found += len(tops[i][qid])
		}
		if found == 0 {
			hints = append(hints, paths[i]+" holds no document for any query, so the page has those of the other run alone; check the file before you judge")
		}
	}
	list := src.say(toJudge(qids, nil, tops[0], tops[1], tops, src.texts, opt.k))
	if len(list) == 0 {
		return report{}, fmt.Errorf("neither %s nor %s holds a document for any query", basePath, candPath)
	}
	return report{opt: opt, Metric: opt.metric, K: opt.k, Drop: opt.drop, MaxDrops: opt.maxDrops, DropRule: "sign-test", Groups: []group{}, Worst: []regression{}, MissingBaseline: []string{}, MissingCandidate: []string{},
		MustLost: []string{}, ToJudge: list, Failures: []string{}, Verdict: cannotTell, sheet: newSheet(list, eval.Qrels{}), texts: src.note(), hints: hints}, nil
}

// topOf returns the first k of hits in trec_eval's order, and none where the one line
// is the document "none" (D087).
func topOf(hits []eval.Hit, k int) []eval.Hit {
	if len(hits) == 1 && hits[0].DocID == "none" {
		return nil
	}
	return eval.Ranked(hits)[:min(k, len(hits))]
}
