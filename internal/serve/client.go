package serve

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// Client sends requests to a server's POST /search.
type Client struct {
	URL  string // the server's base URL
	HTTP *http.Client
}

// Search sends r and returns the server's response.
func (c Client) Search(r Request) (Response, error) {
	resp, _, err := c.SearchContext(context.Background(), r)
	return resp, err
}

// SearchContext sends r under ctx and returns the server's response and
// status, 0 when none came; a status other than 200 is an error that holds
// the status and the body, and a degraded response is an error returned
// with the response.
func (c Client) SearchContext(ctx context.Context, r Request) (Response, int, error) {
	body, err := json.Marshal(r)
	if err != nil {
		return Response{}, 0, err
	}
	return c.SearchBody(ctx, body)
}

// SearchBody sends body, a request already encoded as JSON, under ctx and
// returns what SearchContext returns.
func (c Client) SearchBody(ctx context.Context, body []byte) (Response, int, error) {
	var resp Response
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.URL+"/search", bytes.NewReader(body))
	if err != nil {
		return resp, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := c.HTTP.Do(req)
	if err != nil {
		return resp, 0, err
	}
	defer res.Body.Close() //nolint:errcheck // read to the end below
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return resp, 0, err
	}
	if res.StatusCode != http.StatusOK {
		return resp, res.StatusCode, fmt.Errorf("status %d: %s", res.StatusCode, bytes.TrimSpace(raw))
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return resp, res.StatusCode, err
	}
	if resp.Degraded != "" {
		return resp, res.StatusCode, fmt.Errorf("degraded: %s", resp.Degraded)
	}
	return resp, res.StatusCode, nil
}

// EvalHits returns resp's hits as eval hits.
func (resp Response) EvalHits() []eval.Hit {
	out := make([]eval.Hit, len(resp.Hits))
	for i, h := range resp.Hits {
		out[i] = eval.Hit{DocID: h.ID, Score: h.Score}
	}
	return out
}

// WriteRun sends every query of queries, in ID order, to search as a request
// of mode for k hits, with the query's vector when vectors holds one, and
// writes the hits in the order returned as a TREC run.
func WriteRun(w io.Writer, queries map[string]string, vectors map[string][]float32, mode string, k int, tag string, search func(Request) ([]eval.Hit, error)) error {
	for _, qid := range slices.Sorted(maps.Keys(queries)) {
		hits, err := search(Request{Query: queries[qid], Vector: vectors[qid], K: k, Mode: mode})
		if err != nil {
			return fmt.Errorf("query %s: %w", qid, err)
		}
		if err := eval.WriteRun(w, qid, hits, tag); err != nil {
			return err
		}
	}
	return nil
}
