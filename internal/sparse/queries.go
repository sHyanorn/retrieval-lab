package sparse

import (
	"encoding/json"
	"fmt"
	"io"
)

// ReadQueries reads the queries' vectors as cmd/sparse writes them to
// queries.jsonl: one JSON object a line, the query's ID as "id" beside the
// vector's fields.
func ReadQueries(r io.Reader) (map[string]Vector, error) {
	out := map[string]Vector{}
	dec := json.NewDecoder(r)
	for dec.More() {
		var q struct {
			ID string `json:"id"`
			Vector
		}
		if err := dec.Decode(&q); err != nil {
			return nil, err
		}
		if _, dup := out[q.ID]; dup {
			return nil, fmt.Errorf("query %s twice", q.ID)
		}
		out[q.ID] = q.Vector
	}
	return out, nil
}
