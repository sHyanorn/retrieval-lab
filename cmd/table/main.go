// Command table computes results from run files and writes them into
// docs/BENCHMARKS.md, between marker comments, next to the anchors. By
// default it writes the BM25 tables from <dataset>.run and
// <dataset>.stats.json in -runs; with -reference, the Bleve reference table
// from <dataset>.bleve1.run and <dataset>.bleve2.run; with -dense, the
// BGE-base tables from <dataset>.bge.run and the vectors in -vectors and
// -prebuilt, and with -check nothing is written and the exit status is 1 if
// a result falls short; with -ann, the HNSW tables from
// <dataset>.bge-hnsw-ef<ef>.run and <dataset>.ann.json; with -fusion, the
// fusion tables from the BM25, BGE and fused runs; with -anchor-build, the
// tables of the study's anchor build from the per-query files in -data; with
// -variants, the tables of Bleve's BM25 differences, one at a time, into
// -results and the first of them into -doc; with -serving, the serving
// tables of Results that this system's rounds fill (servingTables); with
// -rerank-served, the tables of Reranking served from round M9's files in -m9
// and the per-query files in -runs (rerankServedTables).
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

type anchor struct {
	dataset      string
	ndcg, recall float64
	docs, tokens int64
}

func main() {
	anchorsPath := flag.String("anchors", "results/anchors.tsv", "anchors file (results/anchors-bge.tsv with -dense and -ann)")
	data := flag.String("data", "", "directory holding the BEIR datasets")
	runs := flag.String("runs", "", "directory holding the run files and index statistics")
	doc := flag.String("doc", "docs/BENCHMARKS.md", "file to update")
	reference := flag.Bool("reference", false, "write the Bleve reference table")
	denseMode := flag.Bool("dense", false, "write the BGE-base tables")
	annMode := flag.Bool("ann", false, "write the HNSW tables")
	fusionMode := flag.Bool("fusion", false, "write the fusion tables (with -anchors results/anchors-fusion.tsv)")
	variants := flag.Bool("variants", false, "write the tables of Bleve's BM25 differences into -results, and their nDCG@10 table into -doc")
	results := flag.String("results", "results/bleve-variants.md", "with -variants: the file for all of its tables")
	anchorBuild := flag.Bool("anchor-build", false, "write the tables of the study's anchor build from -data (with -anchors results/anchors-hnsw.tsv and -data study/results)")
	vectors := flag.String("vectors", "", "with -dense: directory of this project's document vectors, one per dataset")
	prebuilt := flag.String("prebuilt", "", "with -dense: directory of Pyserini's flat indexes, one per dataset")
	check := flag.Bool("check", false, "with -dense: write nothing; exit 1 if a result falls short of the tolerance or a vector of the agreement threshold")
	rerankMode := flag.Bool("rerank", false, "write the BM25 multifield and reranking tables from the per-query files in -runs (with -anchors results/anchors-rerank.tsv)")
	mfAnchors := flag.String("multifield-anchors", "results/anchors-multifield.tsv", "with -rerank: Pyserini's BM25 multifield anchors")
	bge := flag.String("bge", "results/step5/perquery/study/BAAI_bge-base-en-v1.5", "with -rerank: directory of BGE-base's per-query files, <dataset>/exact.tsv")
	servingMode := flag.Bool("serving", false, "write the serving tables of Results from the rounds of -round, the selections in -sel, -price and the builds in -builds")
	rerankServed := flag.Bool("rerank-served", false, "write the tables of Reranking served from round M9's files in -m9 and the per-query files in -runs")
	m9 := flag.String("m9", "results/s4/M9/results", "with -rerank-served: round M9's results, m9.json and the passes' <pass>.json")
	var sf servingFiles
	flag.Func("round", "with -serving: NAME=DIR, a round's directory of cmd/drive (R0, R1, R2a, ...); repeatable, in the order of the rows", func(v string) error {
		name, dir, ok := strings.Cut(v, "=")
		if !ok || name == "" || dir == "" {
			return fmt.Errorf("want NAME=DIR, got %q", v)
		}
		for _, r := range sf.rounds {
			if r.name == name {
				return fmt.Errorf("round %s twice", name)
			}
		}
		sf.rounds = append(sf.rounds, roundDir{name, dir})
		return nil
	})
	flag.StringVar(&sf.sel, "sel", "", "with -serving: directory of cmd/selection's outputs, *.json")
	flag.StringVar(&sf.price, "price", "", `with -serving: JSON file {"read_at": time, "types": {"cpu3g": {"usd_per_vcpu_hour": p, "memory_gb_per_vcpu": g}, "cpu3c": ..., "cpu3m": ...}}`)
	flag.StringVar(&sf.builds, "builds", "", "with -serving: directory of cmd/build's outputs, *.json, for each model's graph of level seed 1")
	flag.Parse()
	if *rerankServed {
		err := func() error {
			buf, err := os.ReadFile(*doc)
			if err != nil {
				return err
			}
			text, err := rerankServedTables(string(buf), rerankServedFiles{m9: *m9, perquery: *runs})
			if err != nil {
				return err
			}
			return os.WriteFile(*doc, []byte(text), 0o644) //nolint:gosec // a tracked text file
		}()
		if err != nil {
			fmt.Fprintln(os.Stderr, "table:", err)
			os.Exit(1)
		}
		return
	}
	if *servingMode {
		err := func() error {
			buf, err := os.ReadFile(*doc)
			if err != nil {
				return err
			}
			text, err := servingTables(string(buf), sf)
			if err != nil {
				return err
			}
			return os.WriteFile(*doc, []byte(text), 0o644) //nolint:gosec // a tracked text file
		}()
		if err != nil {
			fmt.Fprintln(os.Stderr, "table:", err)
			os.Exit(1)
		}
		return
	}
	r := rerankFiles{*rerankMode, *mfAnchors, *bge}
	if err := run(*anchorsPath, *data, *runs, *doc, *results, *reference, *variants, *denseMode, *annMode, *fusionMode, *anchorBuild, *check, *vectors, *prebuilt, r); err != nil {
		fmt.Fprintln(os.Stderr, "table:", err)
		os.Exit(1)
	}
}

// rerankFiles are the options of -rerank.
type rerankFiles struct {
	on             bool
	mfAnchors, bge string
}

func run(anchorsPath, data, runs, doc, results string, reference, variants, denseMode, annMode, fusionMode, anchorBuild, check bool, vectors, prebuilt string, rr rerankFiles) error {
	buf, err := os.ReadFile(doc)
	if err != nil {
		return err
	}
	text := string(buf)
	mean := func(dataset, file string) (eval.Scores, error) {
		return meanOf(filepath.Join(data, dataset), filepath.Join(runs, file))
	}
	var short []string
	switch {
	case rr.on:
		text, err = rerankTables(text, anchorsPath, rr.mfAnchors, runs, rr.bge)
	case annMode:
		text, err = annTables(text, anchorsPath, data, runs)
	case fusionMode:
		text, err = fusionTables(text, anchorsPath, data, runs)
	case anchorBuild:
		text, err = anchorBuildTables(text, anchorsPath, data)
	case denseMode:
		text, short, err = denseTables(text, anchorsPath, runs, vectors, prebuilt, mean)
	default:
		var anchors []anchor
		if anchors, err = readAnchors(anchorsPath); err == nil && reference {
			text, err = referenceTable(text, anchors, mean)
		} else if err == nil && variants {
			text, err = writeVariants(text, results, anchors, data, runs)
		} else if err == nil {
			text, err = mainTables(text, anchors, runs, mean)
		}
	}
	if err != nil {
		return err
	}
	if check {
		if len(short) > 0 {
			return fmt.Errorf("outside the acceptance:\n%s", strings.Join(short, "\n"))
		}
		return nil
	}
	return os.WriteFile(doc, []byte(text), 0o644) //nolint:gosec // a tracked text file
}

func mainTables(text string, anchors []anchor, runs string, mean func(string, string) (eval.Scores, error)) (string, error) {
	var t, s strings.Builder
	t.WriteString("| Dataset | nDCG@10 Pyserini | nDCG@10 here | Δ | R@100 Pyserini | R@100 here | Δ | nDCG@10 agreement |\n|---|---|---|---|---|---|---|---|\n")
	s.WriteString("| Dataset | Non-empty documents, Anserini | here | Tokens, Anserini | here | Δ tokens |\n|---|---|---|---|---|---|\n")
	for _, a := range anchors {
		m, err := mean(a.dataset, a.dataset+".run")
		if err != nil {
			return "", err
		}
		dn, dr := delta(m.NDCG10, a.ndcg), delta(m.Recall100, a.recall)
		fmt.Fprintf(&t, "| %s | %.4f | %.4f | %s | %.4f | %.4f | %s | %s |\n",
			a.dataset, a.ndcg, m.NDCG10, signed(dn), a.recall, m.Recall100, signed(dr), agreement(dn))

		var st bm25.Stats
		raw, err := os.ReadFile(filepath.Join(runs, a.dataset+".stats.json"))
		if err == nil {
			err = json.Unmarshal(raw, &st)
		}
		if err != nil {
			return "", fmt.Errorf("%s statistics: %w", a.dataset, err)
		}
		fmt.Fprintf(&s, "| %s | %d | %d | %d | %d | %+d (%+.4f%%) |\n", a.dataset, a.docs, st.NonEmpty,
			a.tokens, st.Tokens, st.Tokens-a.tokens, 100*float64(st.Tokens-a.tokens)/float64(a.tokens))
	}
	text, err := splice(text, "bm25-flat", t.String())
	if err != nil {
		return "", err
	}
	return splice(text, "index-stats", s.String())
}

func referenceTable(text string, anchors []anchor, mean func(string, string) (eval.Scores, error)) (string, error) {
	var t strings.Builder
	t.WriteString("| Dataset | nDCG@10 Pyserini | Bleve BM25, build 1 | build 2 | Δ, larger |\n|---|---|---|---|---|\n")
	for _, a := range anchors {
		m1, err := mean(a.dataset, a.dataset+".bleve1.run")
		if err != nil {
			return "", err
		}
		m2, err := mean(a.dataset, a.dataset+".bleve2.run")
		if err != nil {
			return "", err
		}
		d1, d2 := delta(m1.NDCG10, a.ndcg), delta(m2.NDCG10, a.ndcg)
		if math.Abs(d2) > math.Abs(d1) {
			d1 = d2
		}
		fmt.Fprintf(&t, "| %s | %.4f | %.4f | %.4f | %s |\n", a.dataset, a.ndcg, m1.NDCG10, m2.NDCG10, signed(d1))
	}
	return splice(text, "bleve-bm25", t.String())
}

// delta is the difference to the anchor of the value as trec_eval prints
// it, to four decimals.
func delta(v, anchor float64) float64 { return math.Round(v*1e4)/1e4 - anchor }

func signed(d float64) string {
	if math.Abs(d) < 5e-5 {
		return "0.0000"
	}
	return fmt.Sprintf("%+.4f", d)
}

// outside is the agreement of a difference beyond SPEC §4's 0.005, which
// -dense -check reports as falling short.
const outside = "outside 0.005"

// agreement classifies an nDCG@10 difference against SPEC §4.
func agreement(d float64) string {
	switch d = math.Abs(d); {
	case d < 5e-5:
		return "all four decimals"
	case d <= 0.0005+5e-5:
		return "three printed decimals"
	case d <= 0.005+5e-5:
		return "within 0.005"
	default:
		return outside
	}
}

// meanOf scores the run at runPath against the test qrels of dataDir. The
// run is read first, and a qrels error is rendered as text: a caller reads
// fs.ErrNotExist as "the run is missing", not as a wrong -data.
func meanOf(dataDir, runPath string) (eval.Scores, error) {
	r, err := readRun(runPath)
	if err != nil {
		return eval.Scores{}, err
	}
	qrels, err := beir.Qrels(dataDir, "test")
	if err != nil {
		return eval.Scores{}, errors.New(err.Error())
	}
	return eval.Mean(eval.Evaluate(qrels, r)), nil
}

func readRun(path string) (eval.Run, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only
	r, err := eval.ReadRun(bufio.NewReader(f))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return r, nil
}

// splice replaces the text between "<!-- name -->" and "<!-- /name -->".
func splice(text, name, table string) (string, error) {
	start, end := "<!-- "+name+" -->\n", "<!-- /"+name+" -->"
	i, j := strings.Index(text, start), strings.Index(text, end)
	if i < 0 || j < i {
		return "", fmt.Errorf("markers for %s not found", name)
	}
	return text[:i+len(start)] + table + text[j:], nil
}

func readAnchors(path string) ([]anchor, error) {
	rows, err := readTSV(path, "dataset\tndcg_cut_10\trecall_100\tdocs_non_empty\ttokens")
	if err != nil {
		return nil, err
	}
	out := make([]anchor, len(rows))
	for n, f := range rows {
		a := anchor{dataset: f[0]}
		var errs [4]error
		a.ndcg, errs[0] = strconv.ParseFloat(f[1], 64)
		a.recall, errs[1] = strconv.ParseFloat(f[2], 64)
		a.docs, errs[2] = strconv.ParseInt(f[3], 10, 64)
		a.tokens, errs[3] = strconv.ParseInt(f[4], 10, 64)
		if err := errors.Join(errs[:]...); err != nil {
			return nil, fmt.Errorf("%s line %d: %w", path, n+2, err)
		}
		out[n] = a
	}
	return out, nil
}

// readTSV reads a tab-separated file whose first line must be header and
// whose other lines have as many fields.
func readTSV(path, header string) ([][]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if lines[0] != header {
		return nil, fmt.Errorf("%s: header %q, want %q", path, lines[0], header)
	}
	width := len(strings.Split(header, "\t"))
	rows := make([][]string, 0, len(lines)-1)
	for n, line := range lines[1:] {
		f := strings.Split(line, "\t")
		if len(f) != width {
			return nil, fmt.Errorf("%s line %d: want %d fields", path, n+2, width)
		}
		rows = append(rows, f)
	}
	return rows, nil
}
