package selection

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strconv"
	"strings"
)

// ParseConfig reads a configuration as Config.String writes it.
func ParseConfig(s string) (Config, error) {
	var c Config
	f := strings.Split(s, "-")
	num := func(field, prefix string) (int, error) {
		v, ok := strings.CutPrefix(field, prefix)
		if !ok {
			return 0, fmt.Errorf("configuration %q: %q does not start with %q", s, field, prefix)
		}
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return 0, fmt.Errorf("configuration %q: %q", s, field)
		}
		return n, nil
	}
	var err error
	switch len(f) {
	case 3:
		c.Encoder, c.Code = f[0], f[1]
		c.EF, err = num(f[2], "ef")
	case 5:
		c.Encoder, c.Code = f[0], f[1]
		var e1, e2, e3 error
		c.EF, e1 = num(f[2], "ef")
		c.DenseDepth, e2 = num(f[3], "d")
		c.BM25Depth, e3 = num(f[4], "b")
		err = errors.Join(e1, e2, e3)
	default:
		err = fmt.Errorf("configuration %q: want 3 or 5 fields", s)
	}
	if err == nil && c.String() != s {
		err = fmt.Errorf("configuration %q reads back as %q", s, c)
	}
	return c, err
}

func formatFloat(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

// WriteGrid writes one build's nDCG@10 of each configuration on each query:
// a header line, "config" and the query IDs, then one line per
// configuration, its name and its values in the header's order, each as
// strconv writes a float64 that reads back to the same value. The fields
// are separated by tabs.
func WriteGrid(w io.Writer, qids []string, configs []Config, values [][]float64) error {
	for i, c := range configs {
		if len(values[i]) != len(qids) {
			return fmt.Errorf("%v: %d values for %d queries", c, len(values[i]), len(qids))
		}
	}
	// A bufio.Writer keeps its first error and returns it from Flush.
	bw := bufio.NewWriter(w)
	_, _ = fmt.Fprintf(bw, "config\t%s\n", strings.Join(qids, "\t")) //nolint:errcheck // Flush reports it
	for i, c := range configs {
		_, _ = bw.WriteString(c.String()) //nolint:errcheck // Flush reports it
		for _, v := range values[i] {
			_, _ = bw.WriteString("\t" + formatFloat(v)) //nolint:errcheck // Flush reports it
		}
		_ = bw.WriteByte('\n') //nolint:errcheck // Flush reports it
	}
	return bw.Flush()
}

// ReadGrid reads a file of WriteGrid: each configuration's nDCG@10 by query.
func ReadGrid(r io.Reader) (map[Config]map[string]float64, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<26)
	if !sc.Scan() {
		return nil, errors.Join(errors.New("grid: no header"), sc.Err())
	}
	head := strings.Split(sc.Text(), "\t")
	if head[0] != "config" {
		return nil, fmt.Errorf("grid: header starts %q, want config", head[0])
	}
	qids := head[1:]
	out := map[Config]map[string]float64{}
	for n := 2; sc.Scan(); n++ {
		f := strings.Split(sc.Text(), "\t")
		if len(f) != len(head) {
			return nil, fmt.Errorf("grid line %d: %d fields, want %d", n, len(f), len(head))
		}
		c, err := ParseConfig(f[0])
		if err != nil {
			return nil, fmt.Errorf("grid line %d: %w", n, err)
		}
		if out[c] != nil {
			return nil, fmt.Errorf("grid line %d: %v twice", n, c)
		}
		m := make(map[string]float64, len(qids))
		for i, q := range qids {
			v, err := strconv.ParseFloat(f[i+1], 64)
			if err != nil {
				return nil, fmt.Errorf("grid line %d, query %s: %w", n, q, err)
			}
			m[q] = v
		}
		if len(m) != len(qids) {
			return nil, errors.New("grid: a query ID twice in the header")
		}
		out[c] = m
	}
	return out, sc.Err()
}

// Points assembles the points of the configurations that keep selects from
// the grids of the three builds, in grids' order. Every configuration must
// be in all three.
func Points(grids [Builds]map[Config]map[string]float64, keep func(Config) bool) ([]Point, error) {
	var out []Point
	for _, c := range slices.SortedFunc(maps.Keys(grids[0]), compareConfig) {
		if !keep(c) {
			continue
		}
		p := Point{Config: c}
		for s := range Builds {
			if p.NDCG[s] = grids[s][c]; p.NDCG[s] == nil {
				return nil, fmt.Errorf("%v is in build 1's grid and not in build %d's", c, s+1)
			}
		}
		out = append(out, p)
	}
	for s := 1; s < Builds; s++ {
		if len(grids[s]) != len(grids[0]) {
			return nil, fmt.Errorf("build %d's grid holds %d configurations, build 1's %d", s+1, len(grids[s]), len(grids[0]))
		}
	}
	return out, nil
}

// WriteReference writes the exact pipelines' nDCG@10 per query: a header,
// then the query, the exact dense run's and the exact hybrid's, by tabs.
func WriteReference(w io.Writer, qids []string, dense, hybrid Reference) error {
	bw := bufio.NewWriter(w)
	_, _ = bw.WriteString("query\tdense\thybrid\n") //nolint:errcheck // Flush reports it
	for _, q := range qids {
		_, _ = fmt.Fprintf(bw, "%s\t%s\t%s\n", q, formatFloat(dense[q]), formatFloat(hybrid[q])) //nolint:errcheck // Flush reports it
	}
	return bw.Flush()
}

// ReadReference reads a file of WriteReference and returns its query IDs in
// file order and the two references.
func ReadReference(r io.Reader) (qids []string, dense, hybrid Reference, err error) {
	sc := bufio.NewScanner(r)
	if !sc.Scan() || sc.Text() != "query\tdense\thybrid" {
		return nil, nil, nil, errors.Join(errors.New("reference: want the header query, dense, hybrid"), sc.Err())
	}
	dense, hybrid = Reference{}, Reference{}
	for n := 2; sc.Scan(); n++ {
		f := strings.Split(sc.Text(), "\t")
		if len(f) != 3 {
			return nil, nil, nil, fmt.Errorf("reference line %d: %d fields, want 3", n, len(f))
		}
		d, err1 := strconv.ParseFloat(f[1], 64)
		h, err2 := strconv.ParseFloat(f[2], 64)
		if err := errors.Join(err1, err2); err != nil {
			return nil, nil, nil, fmt.Errorf("reference line %d: %w", n, err)
		}
		if _, ok := dense[f[0]]; ok {
			return nil, nil, nil, fmt.Errorf("reference line %d: query %s twice", n, f[0])
		}
		qids = append(qids, f[0])
		dense[f[0]], hybrid[f[0]] = d, h
	}
	return qids, dense, hybrid, sc.Err()
}
