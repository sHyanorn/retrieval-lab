// Package store holds the files that cmd/build writes for one dataset and
// model and that cmd/serve maps (D031): the BM25 index, the document
// vectors and IDs, one HNSW graph per level seed, and the name of the model,
// with their SHA-256.
// The vectors and the graphs are mapped read-only, so the page cache holds
// them once for every process that serves them; Bleve maps the BM25 index
// itself. Mapping uses Linux system calls.
package store

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"github.com/sHyanorn/vecindex/hnsw"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/bm25"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
)

// The files of a build directory.
const (
	BM25    = "bm25"        // the index of bm25.Build
	Vectors = "vectors.f32" // the rows of the document vectors, little-endian float32
	IDs     = "docid"       // one document ID per line, for each row in order
	Sums    = "SHA256SUMS"  // the SHA-256 of every other file, as sha256sum writes them
	Model   = "model"       // the name of the model whose vectors these are, and a newline
)

// Graph is the file of the graph built with level seed seed, as
// hnsw.(*Index).WriteAligned writes it.
func Graph(seed uint64) string { return fmt.Sprintf("graph-%d.hnsw", seed) }

// WriteVectors writes the rows of vecs to dir/Vectors and their IDs to
// dir/IDs.
func WriteVectors(dir string, ids []string, vecs []float32) error {
	f, err := os.Create(filepath.Join(dir, Vectors))
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	var b [4]byte
	for _, v := range vecs {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		if _, err = w.Write(b[:]); err != nil {
			break
		}
	}
	if err == nil {
		err = w.Flush()
	}
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, IDs), []byte(strings.Join(ids, "\n")+"\n"), 0o644)
}

// WriteSums writes dir/Sums: the SHA-256 of every file under dir but Sums,
// by path relative to dir in lexical order. It returns them by path.
func WriteSums(dir string) (map[string]string, error) {
	sums := map[string]string{}
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil || rel == Sums {
			return err
		}
		sums[filepath.ToSlash(rel)], err = fileSum(path)
		return err
	})
	if err != nil {
		return nil, err
	}
	var b strings.Builder
	for _, rel := range slices.Sorted(maps.Keys(sums)) {
		b.WriteString(sums[rel] + "  " + rel + "\n")
	}
	return sums, os.WriteFile(filepath.Join(dir, Sums), []byte(b.String()), 0o644)
}

func fileSum(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close() //nolint:errcheck // read-only
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// GraphResult is one graph of a build.
type GraphResult struct {
	Seed    uint64  `json:"seed"`
	Seconds float64 `json:"seconds"`
	SHA256  string  `json:"sha256"`
}

// Result describes a build.
type Result struct {
	Model       string        `json:"model"`
	Docs        int           `json:"docs"`
	Dim         int           `json:"dim"`
	M           int           `json:"m"`
	EfConstruct int           `json:"ef_construction"`
	Workers     int           `json:"workers"`
	BM25Seconds float64       `json:"bm25_seconds"`
	Graphs      []GraphResult `json:"graphs"`
}

// Build writes the build directory out, which must not exist, for the BEIR
// dataset in data and the faiss flat vectors in vectors, whose rows must be
// the corpus's documents in order: the model's name, the BM25 index, the
// vectors and IDs, a graph for each level seed with the parameters of cfg,
// and Sums.
func Build(data, vectors, out, model string, seeds []uint64, cfg hnsw.Config) (*Result, error) {
	ids, vecs, dim, err := dense.ReadFaissFlat(vectors)
	if err != nil {
		return nil, err
	}
	i := 0
	err = beir.Corpus(data, func(d beir.Doc) error {
		if i >= len(ids) || ids[i] != d.ID {
			return fmt.Errorf("document %d of the corpus is %s, row %d of the vectors is not", i, d.ID, i)
		}
		i++
		return nil
	})
	if err == nil && i != len(ids) {
		err = fmt.Errorf("%d documents in the corpus, %d rows of vectors", i, len(ids))
	}
	if err != nil {
		return nil, err
	}
	if err := os.Mkdir(out, 0o755); err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(out, Model), []byte(model+"\n"), 0o644); err != nil { //nolint:gosec // data, not secrets
		return nil, err
	}
	res := &Result{Model: model, Docs: len(ids), Dim: dim, M: cfg.M, EfConstruct: cfg.EfConstruction, Workers: cfg.Workers}
	start := time.Now()
	x, err := bm25.Build(filepath.Join(out, BM25), func(fn func(beir.Doc) error) error { return beir.Corpus(data, fn) })
	if err != nil {
		return nil, err
	}
	if err := x.Close(); err != nil {
		return nil, err
	}
	res.BM25Seconds = time.Since(start).Seconds()
	if err := WriteVectors(out, ids, vecs); err != nil {
		return nil, err
	}
	for _, seed := range seeds {
		g, err := buildGraph(filepath.Join(out, Graph(seed)), vecs, dim, cfg, seed)
		if err != nil {
			return nil, err
		}
		res.Graphs = append(res.Graphs, g)
	}
	sums, err := WriteSums(out)
	if err != nil {
		return nil, err
	}
	for i, g := range res.Graphs {
		res.Graphs[i].SHA256 = sums[Graph(g.Seed)]
	}
	return res, nil
}

// buildGraph builds a graph with level seed seed and writes it to path.
func buildGraph(path string, vecs []float32, dim int, cfg hnsw.Config, seed uint64) (GraphResult, error) {
	cfg.Seed = seed
	start := time.Now()
	g, err := hnsw.Build(vecs, dim, cfg)
	if err != nil {
		return GraphResult{}, err
	}
	secs := time.Since(start).Seconds()
	f, err := os.Create(path)
	if err != nil {
		return GraphResult{}, err
	}
	_, err = g.WriteAligned(f)
	return GraphResult{Seed: seed, Seconds: secs}, errors.Join(err, f.Close())
}

// Store is a build directory opened for serving with one of its graphs.
type Store struct {
	BM25  *bm25.Index
	Dense *dense.Index // IDs in memory, vectors mapped
	Graph *hnsw.Index  // mapped
	maps  [][]byte
}

// Open opens dir's BM25 index, maps its vectors, which must be model's with
// dim values each, and maps the graph of level seed seed. A directory that
// does not name its model is refused: two models of one dimension would
// otherwise serve each other's vectors without an error.
func Open(dir, model string, dim int, seed uint64) (s *Store, err error) {
	s = &Store{}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.Close())
		}
	}()
	got, err := os.ReadFile(filepath.Join(dir, Model))
	if errors.Is(err, fs.ErrNotExist) {
		return s, fmt.Errorf("%s has no %s file: it was built before the model was recorded; build it again", dir, Model)
	}
	if err != nil {
		return s, err
	}
	if g := strings.TrimSuffix(string(got), "\n"); g != model {
		return s, fmt.Errorf("%s holds the vectors of %s, not of %s", dir, g, model)
	}
	ids, err := readIDs(filepath.Join(dir, IDs))
	if err != nil {
		return s, err
	}
	raw, err := s.mapFile(filepath.Join(dir, Vectors))
	if err != nil {
		return s, err
	}
	if len(raw) != 4*dim*len(ids) {
		return s, fmt.Errorf("%s: %d bytes, want %d for %d rows of %d", Vectors, len(raw), 4*dim*len(ids), len(ids), dim)
	}
	// A mapping starts on a page boundary, so the float32 are aligned; the
	// file is little-endian, as the CPUs this runs on.
	vecs := unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), len(raw)/4)
	s.Dense = &dense.Index{IDs: ids, Vecs: vecs}
	g, err := s.mapFile(filepath.Join(dir, Graph(seed)))
	if err != nil {
		return s, err
	}
	if s.Graph, err = hnsw.View(g, vecs, dim); err != nil {
		return s, fmt.Errorf("%s: %w", Graph(seed), err)
	}
	s.BM25, err = bm25.Open(filepath.Join(dir, BM25))
	return s, err
}

// mapFile maps the file at path read-only and shared.
func (s *Store) mapFile(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // the mapping outlives the descriptor
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if st.Size() == 0 {
		return nil, fmt.Errorf("%s is empty", path)
	}
	b, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("map %s: %w", path, err)
	}
	s.maps = append(s.maps, b)
	return b, nil
}

// Close closes the BM25 index and unmaps the files; the store is unusable
// afterwards.
func (s *Store) Close() error {
	var err error
	if s.BM25 != nil {
		err = s.BM25.Close()
	}
	for _, b := range s.maps {
		err = errors.Join(err, syscall.Munmap(b))
	}
	s.maps = nil
	return err
}

func readIDs(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only
	var ids []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		ids = append(ids, sc.Text())
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("%s holds no IDs", path)
	}
	return ids, nil
}
