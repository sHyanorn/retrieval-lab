package bm25

import (
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/blevesearch/bleve/v2"
	"github.com/blevesearch/bleve/v2/analysis"
	index "github.com/blevesearch/bleve_index_api"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

const (
	titleField    = "title"
	multifieldKey = "bm25_multifield_stats"
)

// MultifieldStats are a multifield index's statistics: the documents left
// out, and each field's over the documents indexed.
type MultifieldStats struct {
	Left     int64 `json:"left_out"` // documents whose text is empty after Java's String.trim
	Contents Stats `json:"contents"` // the text
	Title    Stats `json:"title"`
}

// Multifield is an index of BM25 multifield (D042): a document's text in the
// field contents and its title in the field title, as Anserini's
// BeirMultifieldCollection indexes them. A query is scored against each field
// with Lucene's BM25 from that field's own statistics, and a document's score
// is the sum of its two fields'.
type Multifield struct {
	idx    bleve.Index
	r      index.IndexReader
	an     analysis.Analyzer
	stats  MultifieldStats
	fields []scoredField
	accs   sync.Pool // *accumulator
}

// BuildMultifield indexes every document corpus yields, but those whose text
// is empty after Java's String.trim, into a new multifield index at path.
func BuildMultifield(path string, corpus func(func(beir.Doc) error) error) (*Multifield, error) {
	return buildMultifield(path, corpus, batchSize)
}

func buildMultifield(path string, corpus func(func(beir.Doc) error) error, perBatch int) (*Multifield, error) {
	idx, err := buildIndex(path, []string{field, titleField}, corpus, perBatch, multifieldTexts, multifieldKey,
		func(st []Stats, left int64) any { return MultifieldStats{Left: left, Contents: st[0], Title: st[1]} })
	if err != nil {
		return nil, err
	}
	return openMultifield(idx)
}

// multifieldTexts are the texts of d's two fields, or nil when Anserini's
// DefaultLuceneDocumentGenerator.createDocument throws EmptyDocumentException
// for d: its contents, the text, hold nothing but characters up to U+0020,
// which Java's String.trim removes.
func multifieldTexts(d beir.Doc) []string {
	if strings.IndexFunc(d.Text, func(r rune) bool { return r > ' ' }) < 0 {
		return nil
	}
	return []string{d.Text, d.Title}
}

// OpenMultifield opens an index made by BuildMultifield, read-only.
func OpenMultifield(path string) (*Multifield, error) {
	idx, err := bleve.OpenUsing(path, map[string]any{"read_only": true})
	if err != nil {
		return nil, err
	}
	return openMultifield(idx)
}

func openMultifield(idx bleve.Index) (*Multifield, error) {
	x := &Multifield{idx: idx, an: idx.Mapping().AnalyzerNamed(analyzer)}
	err := func() error {
		buf, err := idx.GetInternal([]byte(multifieldKey))
		if err != nil {
			return err
		}
		if buf == nil {
			return fmt.Errorf("no multifield statistics: not an index of BuildMultifield")
		}
		if err := json.Unmarshal(buf, &x.stats); err != nil {
			return fmt.Errorf("multifield statistics: %w", err)
		}
		if x.stats.Contents.NonEmpty == 0 {
			return fmt.Errorf("multifield statistics: no document has a token in its text")
		}
		adv, err := idx.Advanced()
		if err != nil {
			return err
		}
		x.r, err = adv.Reader()
		return err
	}()
	if err != nil {
		idx.Close() //nolint:errcheck // the open error is the one to report
		return nil, err
	}
	for _, f := range []struct {
		name string
		st   Stats
	}{{field, x.stats.Contents}, {titleField, x.stats.Title}} {
		// A field no document has a token in has no statistics in Lucene
		// (IndexSearcher.collectionStatistics is null) and scores nothing:
		// FiQA's titles are all empty.
		if f.st.NonEmpty == 0 {
			continue
		}
		norms := normCache(f.st.avgdl())
		x.fields = append(x.fields, scoredField{f.name, f.st.NonEmpty, &norms})
	}
	docs := x.stats.Contents.Docs
	x.accs.New = func() any { return newAccumulator(docs) }
	return x, nil
}

// Stats returns the index's statistics.
func (x *Multifield) Stats() MultifieldStats { return x.stats }

// Close releases the index.
func (x *Multifield) Close() error {
	err := x.r.Close()
	return cmp.Or(x.idx.Close(), err)
}

// Search returns the top k documents for query as Pyserini ranks them with
// --fields contents=1.0 title=1.0. Anserini's BagOfWordsQueryGenerator makes
// a disjunction per field of one clause per distinct term, boosted by its
// count, and joins the two with boost 1.0. Lucene 10.5.0 rewrites a boost of
// 1.0 away (BoostQuery.rewrite) and flattens the nested disjunctions into one
// (BooleanQuery.rewrite), whose scorers sum every clause's float score in
// double and return a float; so the clause scores of both fields are summed
// in float64 and rounded to float32 once. Ranking and ties are as Search's.
func (x *Multifield) Search(query string, k int) ([]eval.Hit, error) {
	return x.search(query, k, mutation{})
}

func (x *Multifield) search(query string, k int, mut mutation) ([]eval.Hit, error) {
	if k < 1 {
		return nil, fmt.Errorf("k = %d, want at least 1", k)
	}
	acc := x.accs.Get().(*accumulator)
	defer release(&x.accs, acc, mut)
	counts := countTerms(x.an, query)
	terms := slices.Sorted(maps.Keys(counts))
	for _, f := range x.fields {
		if mut.onlyField != "" && f.name != mut.onlyField {
			continue
		}
		for _, t := range terms {
			if err := addPostings(x.r, acc, f, t, float32(counts[t])); err != nil {
				return nil, err
			}
		}
	}
	return topOf(x.r, acc, k, mut)
}
