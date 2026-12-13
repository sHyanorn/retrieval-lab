package sparse

import (
	"slices"
	"strings"
	"testing"
)

func TestReadQueries(t *testing.T) {
	q, err := ReadQueries(strings.NewReader(`{"id":"a","indices":[1,4],"values":[0.5,2]}` + "\n" + `{"id":"b","indices":[],"values":[]}` + "\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(q) != 2 || !slices.Equal(q["a"].Indices, []uint32{1, 4}) || !slices.Equal(q["a"].Values, []float32{0.5, 2}) || len(q["b"].Indices) != 0 {
		t.Errorf("%v", q)
	}
	if _, err := ReadQueries(strings.NewReader(`{"id":"a"}` + "\n" + `{"id":"a"}`)); err == nil {
		t.Error("a query twice: no error")
	}
}
