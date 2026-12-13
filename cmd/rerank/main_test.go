package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
	"github.com/sHyanorn/retrieval-lab/internal/rerank"
)

const minilm = "cross-encoder/ms-marco-MiniLM-L6-v2"

// fake scores a pair by its document's text: the IDs are the text's bytes,
// so a pair's tokens differ with its document, and the logit is looked up
// in logits by the text, 0 if absent. It counts the pairs it scores and
// creates stopAt once it has scored stopAfter; later pairs wait until the
// file exists and made is closed, so the run cannot hand out every pair
// before the file appears however the threads are scheduled.
type fake struct {
	logits    map[string]float32
	scored    atomic.Int64
	stopAt    string
	stopAfter int64
	made      chan struct{}
}

func (f *fake) Pair(_, doc string) (ids, types []int64) {
	for _, b := range []byte(doc) {
		ids = append(ids, int64(b))
	}
	return ids, make([]int64, len(ids))
}

func (f *fake) Logit(ids, _ []int64) (float32, error) {
	b := make([]byte, len(ids))
	for i, id := range ids {
		b[i] = byte(id)
	}
	if n := f.scored.Add(1); f.stopAt != "" && n == f.stopAfter {
		err := os.WriteFile(f.stopAt, nil, 0o644)
		close(f.made)
		if err != nil {
			return 0, err
		}
	} else if f.stopAt != "" && n > f.stopAfter {
		<-f.made
	}
	return f.logits[string(b)], nil
}

// dataset writes a BEIR dataset of docs documents, whose texts are "text
// d000" and so on, and two test queries, and a first-stage run of both over
// all documents whose scores tie in threes, with its sums file. It returns
// the dataset's directory, the run and the sums file.
func dataset(t *testing.T, docs int) (data, run, sums string) {
	t.Helper()
	dir := t.TempDir()
	data = filepath.Join(dir, "data")
	if err := os.MkdirAll(filepath.Join(data, "qrels"), 0o755); err != nil {
		t.Fatal(err)
	}
	var corpus, runText bytes.Buffer
	for i := range docs {
		fmt.Fprintf(&corpus, `{"_id": "d%03d", "title": "", "text": "text d%03d"}`+"\n", i, i)
	}
	for _, q := range []string{"q1", "q2"} {
		for i := range docs {
			fmt.Fprintf(&runText, "%s Q0 d%03d %d %d first\n", q, i, i+1, 1000-i/3)
		}
	}
	files := map[string]string{
		"corpus.jsonl":   corpus.String(),
		"queries.jsonl":  `{"_id": "q1", "text": "first query"}` + "\n" + `{"_id": "q2", "text": "second query"}` + "\n",
		"qrels/test.tsv": "query-id\tcorpus-id\tscore\nq1\td001\t1\nq1\td004\t2\nq2\td010\t1\n",
	}
	for name, text := range files {
		if err := os.WriteFile(filepath.Join(data, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	run = filepath.Join(dir, "runs", "toy.first.run")
	if err := os.MkdirAll(filepath.Dir(run), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(run, runText.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(runText.Bytes())
	sums = filepath.Join(dir, "first.sha256")
	if err := os.WriteFile(sums, []byte(hex.EncodeToString(sum[:])+"  toy.first.run\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return data, run, sums
}

// rerankInto runs the command with the fake scorer s, or with MiniLM if s
// is nil, writing the score file and runs into out.
func rerankInto(t *testing.T, s scorer, data, firstRun, sums, depths, out string, threads int, stopAt string) error {
	t.Helper()
	c := config{
		model: minilm, data: data, firsts: []string{firstRun + "@" + depths}, sums: []string{sums},
		scores: filepath.Join(out, "scores.tsv"), out: out, perQuery: filepath.Join(out, "perquery"),
		threads: threads, stopAt: stopAt, assets: os.Getenv("RL_MODEL_DIR"), ort: os.Getenv("RL_ORT_LIB"),
	}
	open := func(config) (scorer, error) { return s, nil }
	if s == nil {
		open = openModel
	}
	var stdout bytes.Buffer
	return run(c, &stdout, open)
}

func read(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// TestOrder: the first stage's top 10 of q1 are d002 d001 d000 d005 d004
// d003 d008 d007 d006 d011 (scores tie in threes, ties by ID descending, so
// d009 falls out and d011 comes in); their logits tie, and the reranked run
// must order them by logit and then ID descending, each logit reading back
// as the same float32, and count each query's tokens and FLOPs.
// parse32 reads a logit as the score file and run hold it.
func parse32(t *testing.T, text string) float32 {
	t.Helper()
	v, err := strconv.ParseFloat(text, 32)
	if err != nil {
		t.Fatal(err)
	}
	return float32(v)
}

func TestOrder(t *testing.T) {
	third := float32(1) / 3
	logits := map[string]float32{
		"text d001": 2.5, "text d000": 2.5, "text d007": 1, "text d002": 1, "text d011": 1, "text d005": third,
		"text d009": 9, // not a candidate at 10
	}
	want := []string{"d001", "d000", "d011", "d007", "d002", "d005", "d008", "d006", "d004", "d003"}
	check := func(hits []eval.Hit) error {
		var got []string
		for _, h := range hits {
			got = append(got, h.DocID)
		}
		if !slices.Equal(got, want) {
			return fmt.Errorf("order %v, want %v", got, want)
		}
		return nil
	}

	data, run, sums := dataset(t, 30)
	out := t.TempDir()
	if err := rerankInto(t, &fake{logits: logits}, data, run, sums, "10", out, 2, ""); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(out, "toy.first.minilm-k10.run"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	var lines []eval.Hit
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var qid, q0, doc, text, tag string
		var rank int
		if _, err := fmt.Sscan(sc.Text(), &qid, &q0, &doc, &rank, &text, &tag); err != nil {
			t.Fatal(err)
		}
		score, err := strconv.ParseFloat(text, 64)
		if err != nil {
			t.Fatal(err)
		}
		if doc == "d005" && parse32(t, text) != third {
			t.Errorf("logit %v written as %s", third, text)
		}
		if qid == "q1" {
			if rank != len(lines)+1 || tag != "minilm-k10" {
				t.Fatalf("line %q: rank or tag", sc.Text())
			}
			lines = append(lines, eval.Hit{DocID: doc, Score: score})
		}
	}
	if err := check(lines); err != nil {
		t.Error(err)
	}
	// trec_eval reads the file in the same order.
	if err := check(eval.Ranked(lines)); err != nil {
		t.Errorf("as trec_eval ranks it: %v", err)
	}
	for line := range strings.Lines(string(read(t, filepath.Join(out, "scores.tsv")))) {
		f := strings.Fields(line)
		if f[1] == "d005" && parse32(t, f[3]) != third {
			t.Errorf("score file: logit %v written as %s", third, f[3])
		}
	}
	qf, err := os.Open(filepath.Join(out, "perquery", "toy.first.minilm-k10.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	defer qf.Close() //nolint:errcheck // read-only
	qs, err := eval.ReadStageQueries(qf)
	if err != nil {
		t.Fatal(err)
	}
	// Ten candidates of 9 tokens each, "text d0NN".
	for _, q := range qs {
		if q.Tokens != 90 || q.FLOPs != 10*rerank.Models[minilm].FLOPs(9) {
			t.Errorf("query %s: %d tokens and %d FLOPs, want 90 and %d", q.QID, q.Tokens, q.FLOPs, 10*rerank.Models[minilm].FLOPs(9))
		}
	}
	broken := slices.Clone(lines)
	reorder(broken, true)
	if err := check(broken); err == nil {
		t.Error("ties by document ID ascending pass")
	}
}

// TestDepthFromDeeperScores: the run at k 20 taken from the scores of the
// top 100 equals a fresh rerank of the top 20, byte for byte, with the fake
// scorer and, when RL_MODEL_DIR and RL_ORT_LIB are set, with MiniLM.
func TestDepthFromDeeperScores(t *testing.T) {
	logits := map[string]float32{}
	for i := range 120 {
		logits[fmt.Sprintf("text d%03d", i)] = float32(i % 7)
	}
	scorers := map[string]scorer{"fake": &fake{logits: logits}}
	switch {
	case os.Getenv("RL_MODEL_DIR") != "" && os.Getenv("RL_ORT_LIB") != "":
		scorers["MiniLM"] = nil
	case os.Getenv("RL_REQUIRE_MODEL") != "":
		t.Fatal("RL_MODEL_DIR and RL_ORT_LIB must be set")
	default:
		t.Log("RL_MODEL_DIR or RL_ORT_LIB not set: the fake scorer alone")
	}
	for name, s := range scorers {
		t.Run(name, func(t *testing.T) {
			data, run, sums := dataset(t, 120)
			deep, fresh := t.TempDir(), t.TempDir()
			if err := rerankInto(t, s, data, run, sums, "20,100", deep, 2, ""); err != nil {
				t.Fatal(err)
			}
			if err := rerankInto(t, s, data, run, sums, "20", fresh, 2, ""); err != nil {
				t.Fatal(err)
			}
			for _, f := range []string{"toy.first.minilm-k20.run", "perquery/toy.first.minilm-k20.tsv"} {
				if !bytes.Equal(read(t, filepath.Join(deep, f)), read(t, filepath.Join(fresh, f))) {
					t.Errorf("%s differs", f)
				}
			}
		})
	}
}

// TestResume: a score file stopped by the stop file, then cut in the middle
// of a line, and continued, equals one written without a stop.
func TestResume(t *testing.T) {
	logits := map[string]float32{}
	for i := range 40 {
		logits[fmt.Sprintf("text d%03d", i)] = float32(i%5) / 3
	}
	data, run, sums := dataset(t, 40)
	whole, parts := t.TempDir(), t.TempDir()
	if err := rerankInto(t, &fake{logits: logits}, data, run, sums, "10,40", whole, 3, ""); err != nil {
		t.Fatal(err)
	}

	stop := filepath.Join(t.TempDir(), "QUIET")
	f := &fake{logits: logits, stopAt: stop, stopAfter: 25, made: make(chan struct{})}
	err := rerankInto(t, f, data, run, sums, "10,40", parts, 3, stop)
	if !errors.Is(err, errStopped) {
		t.Fatalf("with the stop file: %v, want errStopped", err)
	}
	scores := filepath.Join(parts, "scores.tsv")
	lines := strings.Count(string(read(t, scores)), "\n")
	if lines < 25 || lines >= 80 {
		t.Fatalf("stopped with %d lines, want from 25 to 79", lines)
	}
	if _, err := os.Stat(filepath.Join(parts, "toy.first.minilm-k10.run")); err == nil {
		t.Fatal("a stopped run wrote a reranked run")
	}
	// A stop in the middle of a line.
	if err := os.WriteFile(scores, append(read(t, scores), "q2\td0"...), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(stop); err != nil {
		t.Fatal(err)
	}
	f2 := &fake{logits: logits}
	if err := rerankInto(t, f2, data, run, sums, "10,40", parts, 3, stop); err != nil {
		t.Fatal(err)
	}
	if got := f2.scored.Load(); got != int64(80-lines) {
		t.Errorf("continued with %d pairs, want %d", got, 80-lines)
	}
	for _, name := range []string{"scores.tsv", "toy.first.minilm-k10.run", "toy.first.minilm-k40.run", "perquery/toy.first.tsv", "perquery/scores.tsv.sha256"} {
		if !bytes.Equal(read(t, filepath.Join(whole, name)), read(t, filepath.Join(parts, name))) {
			t.Errorf("%s differs from the run without a stop", name)
		}
	}
}

func TestRefusesOtherPairs(t *testing.T) {
	data, run, sums := dataset(t, 30)
	out := t.TempDir()
	if err := os.WriteFile(filepath.Join(out, "scores.tsv"), []byte("q1\td001\t9\t0.5\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	f := &fake{}
	err := rerankInto(t, f, data, run, sums, "10", out, 1, "")
	if err == nil || !strings.Contains(err.Error(), "not the pair of this place") {
		t.Fatalf("a score file of other pairs: %v", err)
	}
	if f.scored.Load() != 0 {
		t.Fatal("pairs were scored")
	}
}

func TestRefusesChangedInput(t *testing.T) {
	data, run, sums := dataset(t, 30)
	b := read(t, run)
	if err := os.WriteFile(run, bytes.Replace(b, []byte(" 1000 "), []byte(" 1001 "), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	f := &fake{}
	err := rerankInto(t, f, data, run, sums, "10", out, 1, "")
	if err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("a changed first stage: %v", err)
	}
	if f.scored.Load() != 0 {
		t.Fatal("pairs were scored")
	}
	if _, err := os.Stat(filepath.Join(out, "scores.tsv")); err == nil {
		t.Fatal("a score file was written")
	}
}

func TestRefusesOtherModel(t *testing.T) {
	data, run, sums := dataset(t, 30)
	out := t.TempDir()
	// q1's first pair, d002, with a token count the fake does not make.
	if err := os.WriteFile(filepath.Join(out, "scores.tsv"), []byte("q1\td002\t10\t0.5\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	f := &fake{}
	err := rerankInto(t, f, data, run, sums, "10", out, 1, "")
	if err == nil || !strings.Contains(err.Error(), "another model") {
		t.Fatalf("a score file of another model: %v", err)
	}
	if f.scored.Load() != 0 {
		t.Fatal("pairs were scored")
	}
}

func TestRefusesTwoFirstsOfOneName(t *testing.T) {
	data, firstRun, sums := dataset(t, 30)
	out := t.TempDir()
	c := config{model: minilm, data: data, firsts: []string{firstRun + "@10", firstRun + "@20"}, sums: []string{sums},
		scores: filepath.Join(out, "scores.tsv"), out: out, threads: 1}
	err := run(c, io.Discard, func(config) (scorer, error) { return &fake{}, nil })
	if err == nil || !strings.Contains(err.Error(), "another first stage") {
		t.Fatalf("two first stages of one name: %v", err)
	}
}
