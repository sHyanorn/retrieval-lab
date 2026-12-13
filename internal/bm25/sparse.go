package bm25

import (
	"context"
	"fmt"

	index "github.com/blevesearch/bleve_index_api"
)

// This file gives what a sparse copy of BM25 flat needs (D027): each term's
// contribution to each document's score, which a query's term counts then
// weight.

// Terms returns the terms of BM25 flat's field in the dictionary's order,
// ascending by bytes.
func (x *Index) Terms() ([]string, error) {
	d, err := x.r.FieldDict(field)
	if err != nil {
		return nil, err
	}
	defer d.Close() //nolint:errcheck // read-only
	var terms []string
	for {
		e, err := d.Next()
		if err != nil {
			return nil, err
		}
		if e == nil {
			return terms, nil
		}
		terms = append(terms, e.Term)
	}
}

// Contributions calls fn for every document that holds term, with the
// document's ID and the score the term adds to it in a clause of boost 1:
// Lucene's BM25 term score with idf as the weight, as the evaluations of
// this package compute it, rounded to float32.
func (x *Index) Contributions(term string, fn func(id string, v float32) error) error {
	tfr, err := x.r.TermFieldReader(context.Background(), []byte(term), field, true, true, false)
	if err != nil {
		return err
	}
	defer tfr.Close() //nolint:errcheck // read-only
	df := int64(tfr.Count())
	if df == 0 {
		return nil
	}
	weight := idf(df, x.stats.NonEmpty)
	var d index.TermFieldDoc
	for {
		p, err := tfr.Next(&d)
		if err != nil {
			return err
		}
		if p == nil {
			return nil
		}
		id, err := x.r.ExternalID(p.ID)
		if err != nil {
			return fmt.Errorf("term %q: %w", term, err)
		}
		if err := fn(id, scoreOf(weight, product(p, &x.norms))); err != nil {
			return err
		}
	}
}

// QueryTerms returns the analyzed terms of query with the number of times
// each occurs, the boosts of Anserini's BagOfWordsQueryGenerator.
func (x *Index) QueryTerms(query string) map[string]int { return x.terms(query) }
