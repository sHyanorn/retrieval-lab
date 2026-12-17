package serve

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
)

// TimeRecord is one query of one pass of cmd/serve -times: its time in
// process and its stages', in nanoseconds. Records written before the wait
// was recorded have no wait_ns and read with Wait 0.
type TimeRecord struct {
	Config string `json:"config"` // the configuration timed, as selection.Config writes it
	Seed   uint64 `json:"seed"`   // the level seed of the graph
	Pass   int    `json:"pass"`
	Query  string `json:"query"`
	Total  int64  `json:"total_ns"`
	Encode int64  `json:"encode_ns"`
	BM25   int64  `json:"bm25_ns"`
	Dense  int64  `json:"dense_ns"`
	Fuse   int64  `json:"fuse_ns"`
	Wait   int64  `json:"wait_ns"`
}

// ReadTimes reads the JSON lines that cmd/serve -times writes; unknown
// fields are an error.
func ReadTimes(r io.Reader) ([]TimeRecord, error) {
	var out []TimeRecord
	sc := bufio.NewScanner(r)
	for n := 1; sc.Scan(); n++ {
		dec := json.NewDecoder(bytes.NewReader(sc.Bytes()))
		dec.DisallowUnknownFields()
		var t TimeRecord
		if err := dec.Decode(&t); err != nil {
			return nil, fmt.Errorf("line %d: %w", n, err)
		}
		out = append(out, t)
	}
	return out, sc.Err()
}
