package bm25

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// multifieldCorpus: "d"'s text holds only characters that Java's trim
// removes, so it is not indexed, title included; "e"'s text is a no-break
// space, which trim keeps, so it is indexed with no token in either field
// ("The" is a stop word); "b" has no title.
var multifieldCorpus = []beir.Doc{
	{ID: "a", Title: "Cat", Text: "cat dog"},
	{ID: "b", Text: "fish and the cat"},
	{ID: "c", Title: "Dog bird", Text: "bird"},
	{ID: "d", Title: "Cat cat", Text: " \t\n\x00\x1f"},
	{ID: "e", Title: "The", Text: " "},
	{ID: "f", Title: "Fish", Text: "cat fish cat"},
}

func buildMultifieldFrom(t *testing.T, docs []beir.Doc) *Multifield {
	t.Helper()
	x, err := buildMultifield(filepath.Join(t.TempDir(), "idx"), func(fn func(beir.Doc) error) error {
		for _, d := range docs {
			if err := fn(d); err != nil {
				return err
			}
		}
		return nil
	}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { x.Close() }) //nolint:errcheck // test cleanup
	return x
}

func TestMultifieldStats(t *testing.T) {
	want := MultifieldStats{
		Left:     1,
		Contents: Stats{Docs: 5, NonEmpty: 4, Tokens: 2 + 2 + 1 + 0 + 3},
		Title:    Stats{Docs: 5, NonEmpty: 3, Tokens: 1 + 0 + 2 + 0 + 1},
	}
	if got := buildMultifieldFrom(t, multifieldCorpus).Stats(); got != want {
		t.Fatalf("stats = %+v, want %+v", got, want)
	}
}

// handScores checks search against scores worked by hand for "cat cat
// fish". Text: four documents with a token, 8 tokens, avgdl 2; cat in a, b
// and f, idf log(1 + 1.5/3.5); fish in b and f, idf log(1 + 2.5/2.5).
// Title: three documents with a token (a, c, f; d is not indexed), 4 tokens,
// avgdl 4/3; cat in a and fish in f, each idf log(1 + 2.5/1.5). cat's clauses
// have boost 2.
func handScores(search func(string, int) ([]eval.Hit, error)) error {
	bm := func(w, tf, length, avgdl float64) float64 {
		return w * tf / (tf + 0.9*(0.6+0.4*length/avgdl))
	}
	catText, fishText, title := math.Log(1+1.5/3.5), math.Log(2), math.Log(1+2.5/1.5)
	want := []struct {
		id    string
		score float64
	}{
		{"a", bm(2*catText, 1, 2, 2) + bm(2*title, 1, 1, 4.0/3)},
		{"f", bm(2*catText, 2, 3, 2) + bm(fishText, 1, 3, 2) + bm(title, 1, 1, 4.0/3)},
		{"b", bm(2*catText, 1, 2, 2) + bm(fishText, 1, 2, 2)},
	}
	hits, err := search("cat cat fish", 10)
	if err != nil {
		return err
	}
	if len(hits) != len(want) {
		return fmt.Errorf("got %d hits, want %d: %v", len(hits), len(want), hits)
	}
	for i, w := range want {
		// Scores come rounded to four decimals.
		if hits[i].DocID != w.id || math.Abs(hits[i].Score-w.score) > 1e-4 {
			return fmt.Errorf("hit %d = %v, want %s with %.6f; all: %v", i, hits[i], w.id, w.score, hits)
		}
	}
	return nil
}

func TestMultifieldScoresByHand(t *testing.T) {
	if err := handScores(buildMultifieldFrom(t, multifieldCorpus).Search); err != nil {
		t.Fatal(err)
	}
}

func TestMultifieldOneFieldFails(t *testing.T) {
	x := buildMultifieldFrom(t, multifieldCorpus)
	for _, f := range []string{field, titleField} {
		err := handScores(func(q string, k int) ([]eval.Hit, error) { return x.search(q, k, mutation{onlyField: f}) })
		if err == nil {
			t.Errorf("scoring %s alone passes", f)
		}
		t.Logf("%s alone: %v", f, err)
	}
}

func TestMultifieldLeavesOutEmptyText(t *testing.T) {
	x := buildMultifieldFrom(t, multifieldCorpus)
	hits, err := x.Search("cat", 10)
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range hits {
		if h.DocID == "d" {
			t.Fatalf("d, whose text is empty after trim, is returned: %v", hits)
		}
	}
	if len(hits) != 3 {
		t.Fatalf("hits = %v, want a, b and f", hits)
	}
}

func TestMultifieldWithoutTitles(t *testing.T) {
	// No document has a title token: the title field scores nothing, and
	// the run equals BM25 flat's, whose one field then holds the text alone.
	docs := []beir.Doc{{ID: "a", Text: "cat dog"}, {ID: "b", Title: "the", Text: "cat"}, {ID: "c", Text: "dog"}}
	m := buildMultifieldFrom(t, docs)
	flat := buildFrom(t, docs)
	got, err := m.Search("cat dog", 10)
	if err != nil {
		t.Fatal(err)
	}
	want, err := flat.Search("cat dog", 10)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("multifield %v, flat %v", got, want)
	}
}
