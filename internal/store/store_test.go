package store_test

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/vecindex/hnsw"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
	"github.com/sHyanorn/retrieval-lab/internal/store"
)

const testDim = 8

// testData writes a corpus of n documents of random words to a BEIR
// directory and random vectors for them, in corpus order, to a faiss flat
// directory.
func testData(t *testing.T, n int) (data, vectors string, ids []string, vecs []float32) {
	t.Helper()
	r := rand.New(rand.NewPCG(1, 2))
	words := strings.Fields("apple banana cherry delta echo fig grape hotel india juliet kilo lima")
	data, vectors = t.TempDir(), t.TempDir()
	var corpus bytes.Buffer
	for i := range n {
		id := fmt.Sprintf("d%03d", i)
		var text []string
		for range 3 + r.IntN(8) {
			text = append(text, words[r.IntN(len(words))])
		}
		line, err := json.Marshal(beir.Doc{ID: id, Title: words[i%len(words)], Text: strings.Join(text, " ")})
		if err != nil {
			t.Fatal(err)
		}
		corpus.Write(append(line, '\n'))
		ids = append(ids, id)
		for range testDim {
			vecs = append(vecs, float32(r.NormFloat64()))
		}
	}
	if err := os.WriteFile(filepath.Join(data, "corpus.jsonl"), corpus.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := dense.WriteFaissFlat(vectors, ids, vecs, testDim); err != nil {
		t.Fatal(err)
	}
	return data, vectors, ids, vecs
}

var testCfg = hnsw.Config{M: 4, EfConstruction: 20, Workers: 1}

const testModel = "test/model"

// TestBuildAndOpen builds a directory and opens it as cmd/serve does: the
// mapped vectors and IDs are the input's, each mapped graph is the graph a
// build in memory gives, the BM25 index ranks as one built directly, and
// SHA256SUMS holds every file.
func TestBuildAndOpen(t *testing.T) {
	data, vectors, ids, vecs := testData(t, 60)
	out := filepath.Join(t.TempDir(), "build")
	res, err := store.Build(data, vectors, out, testModel, []uint64{1, 2}, testCfg)
	if err != nil {
		t.Fatal(err)
	}
	direct, err := bm25.Build(t.TempDir(), func(fn func(beir.Doc) error) error { return beir.Corpus(data, fn) })
	if err != nil {
		t.Fatal(err)
	}
	defer direct.Close() //nolint:errcheck // read-only
	var files []string
	for _, seed := range []uint64{1, 2} {
		s, err := store.Open(out, testModel, testDim, seed, dense.Float32)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(s.Dense.IDs, ids) || !slices.Equal(s.Dense.Vecs, vecs) {
			t.Errorf("seed %d: the mapped IDs or vectors differ from the input", seed)
		}
		cfg := testCfg
		cfg.Seed = seed
		g, err := hnsw.Build(vecs, testDim, cfg)
		if err != nil {
			t.Fatal(err)
		}
		var want, got bytes.Buffer
		if _, err := g.WriteTo(&want); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Graph.WriteTo(&got); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Bytes(), want.Bytes()) {
			t.Errorf("seed %d: the mapped graph differs from one built in memory", seed)
		}
		for _, q := range []string{"apple", "banana cherry", "kilo lima india"} {
			a, err := s.BM25.Search(q, 10)
			if err != nil {
				t.Fatal(err)
			}
			b, err := direct.Search(q, 10)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(a, b) {
				t.Errorf("seed %d, %q: %v, want %v", seed, q, a, b)
			}
		}
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if res.Graphs[0].SHA256 == res.Graphs[1].SHA256 {
		t.Error("the graphs of seeds 1 and 2 have the same SHA-256")
	}
	err = filepath.WalkDir(out, func(path string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			rel, _ := filepath.Rel(out, path) //nolint:errcheck // path is under out
			files = append(files, filepath.ToSlash(rel))
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(out, store.Sums))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	var listed []string
	for sc := bufio.NewScanner(f); sc.Scan(); {
		sum, rel, _ := strings.Cut(sc.Text(), "  ")
		raw, err := os.ReadFile(filepath.Join(out, rel))
		if err != nil {
			t.Fatal(err)
		}
		if h := sha256.Sum256(raw); hex.EncodeToString(h[:]) != sum {
			t.Errorf("%s: listed %s, is %x", rel, sum, h)
		}
		listed = append(listed, rel)
	}
	files = slices.DeleteFunc(files, func(s string) bool { return s == store.Sums })
	slices.Sort(files)
	if !slices.Equal(listed, files) {
		t.Errorf("%s lists %v, the directory holds %v", store.Sums, listed, files)
	}
	for _, g := range res.Graphs {
		if !slices.Contains(listed, store.Graph(g.Seed)) || len(g.SHA256) != 64 {
			t.Errorf("graph of seed %d: %+v", g.Seed, g)
		}
	}
}

func TestBuildRejects(t *testing.T) {
	data, vectors, ids, vecs := testData(t, 20)
	slices.Reverse(ids)
	reversed := t.TempDir()
	if err := dense.WriteFaissFlat(reversed, ids, vecs, testDim); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Build(data, reversed, filepath.Join(t.TempDir(), "b"), testModel, []uint64{1}, testCfg); err == nil || !strings.Contains(err.Error(), "document 0") {
		t.Errorf("vectors in another order: got %v", err)
	}
	out := filepath.Join(t.TempDir(), "b")
	if _, err := store.Build(data, vectors, out, testModel, []uint64{1}, testCfg); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Build(data, vectors, out, testModel, []uint64{1}, testCfg); err == nil {
		t.Error("an existing output directory accepted")
	}
	if _, err := store.Open(out, testModel, testDim+1, 1, dense.Float32); err == nil || !strings.Contains(err.Error(), "bytes, want") {
		t.Errorf("vectors of another dimension: got %v", err)
	}
	if _, err := store.Open(out, testModel, testDim, 2, dense.Float32); err == nil {
		t.Error("a graph that was not built opened")
	}
	if _, err := store.Open(out, "other/model", testDim, 1, dense.Float32); err == nil || !strings.Contains(err.Error(), "holds the vectors of "+testModel) {
		t.Errorf("another model of the same dimension: got %v", err)
	}
	if err := os.Remove(filepath.Join(out, store.Model)); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Open(out, testModel, testDim, 1, dense.Float32); err == nil || !strings.Contains(err.Error(), "build it again") {
		t.Errorf("a directory built before the model was recorded: got %v", err)
	}
}

// TestCodesAreMapped opens a build with each code: the mapped codes and the
// range read back are those dense.Encode gives for the vectors. A
// directory without the range, or with a code file of the wrong length, is
// refused.
func TestCodesAreMapped(t *testing.T) {
	data, vectors, _, vecs := testData(t, 60)
	out := filepath.Join(t.TempDir(), "build")
	res, err := store.Build(data, vectors, out, testModel, []uint64{1}, testCfg)
	if err != nil {
		t.Fatal(err)
	}
	want, err := dense.Encode(vecs, testDim)
	if err != nil {
		t.Fatal(err)
	}
	for _, code := range []dense.Code{dense.Int8, dense.Binary} {
		s, err := store.Open(out, testModel, testDim, 1, code)
		if err != nil {
			t.Fatal(err)
		}
		c := s.Codes
		if !slices.Equal(c.Range.Min, want.Range.Min) || !slices.Equal(c.Range.Max, want.Range.Max) {
			t.Errorf("%s: the range read back differs", code)
		}
		if code == dense.Int8 && (!slices.Equal(c.Int8, want.Int8) || c.Bits != nil) || code == dense.Binary && (!slices.Equal(c.Bits, want.Bits) || c.Int8 != nil) {
			t.Errorf("%s: the mapped codes differ from dense.Encode's", code)
		}
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if res.ConstantBits < 0 || res.ConstantBits > testDim {
		t.Errorf("constant bits %d of %d", res.ConstantBits, testDim)
	}
	b, err := os.ReadFile(filepath.Join(out, store.BinaryCodes))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(out, store.BinaryCodes), b[:len(b)-8], 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Open(out, testModel, testDim, 1, dense.Binary); err == nil || !strings.Contains(err.Error(), "bytes, want") {
		t.Errorf("binary codes one row short: got %v", err)
	}
	if err := os.Remove(filepath.Join(out, store.Int8Range)); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Open(out, testModel, testDim, 1, dense.Int8); err == nil || !strings.Contains(err.Error(), "build it again") {
		t.Errorf("a directory without the range: got %v", err)
	}
	if s, err := store.Open(out, testModel, testDim, 1, dense.Float32); err != nil || s.Codes != nil {
		t.Errorf("float32 needs no codes: %v", err)
	} else {
		s.Close() //nolint:errcheck // test
	}
}

// TestFiles opens a copy of a build holding only Files for each code, and
// requires Open to fail once any of the files outside the BM25 index is
// missing: Files names what Open reads and no more.
func TestFiles(t *testing.T) {
	data, vectors, _, _ := testData(t, 40)
	out := filepath.Join(t.TempDir(), "build")
	if _, err := store.Build(data, vectors, out, testModel, []uint64{1, 2}, testCfg); err != nil {
		t.Fatal(err)
	}
	sizes := map[dense.Code]int64{}
	for _, code := range []dense.Code{dense.Float32, dense.Int8, dense.Binary} {
		files, err := store.Files(out, 2, code)
		if err != nil {
			t.Fatal(err)
		}
		copyOf := func(skip string) string {
			dir := t.TempDir()
			for _, f := range files {
				if f == skip {
					continue
				}
				rel, err := filepath.Rel(out, f)
				if err != nil {
					t.Fatal(err)
				}
				b, err := os.ReadFile(f)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll(filepath.Dir(filepath.Join(dir, rel)), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(dir, rel), b, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			return dir
		}
		s, err := store.Open(copyOf(""), testModel, testDim, 2, code)
		if err != nil {
			t.Fatalf("%s: Open of Files alone: %v", code, err)
		}
		s.Close() //nolint:errcheck // read-only
		for _, f := range files {
			if strings.HasPrefix(f, filepath.Join(out, store.BM25)+string(filepath.Separator)) {
				continue
			}
			if s, err := store.Open(copyOf(f), testModel, testDim, 2, code); err == nil {
				s.Close() //nolint:errcheck // read-only
				t.Errorf("%s: Open succeeded without %s", code, f)
			}
		}
		var total int64
		for _, f := range files {
			st, err := os.Stat(f)
			if err != nil {
				t.Fatal(err)
			}
			total += st.Size()
		}
		if sizes[code], err = store.Bytes(out, 2, code); err != nil || sizes[code] != total {
			t.Fatalf("%s: Bytes = %d (%v), want %d", code, sizes[code], err, total)
		}
	}
	if sizes[dense.Float32] >= min(sizes[dense.Binary], sizes[dense.Int8]) {
		t.Errorf("bytes served %v, want float32 the fewest", sizes)
	}
}
