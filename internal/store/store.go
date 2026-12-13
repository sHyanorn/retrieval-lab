// Package store holds the files that cmd/build writes for one dataset and
// model and that cmd/serve maps (D031): the BM25 index, the document
// vectors and IDs, one HNSW graph per level seed, the int8 and binary codes
// of the vectors, and the name of the model, with their SHA-256.
// The vectors, the graphs and the codes are mapped read-only, so the page
// cache holds them once for every process that serves them; Bleve maps the
// BM25 index itself. Mapping uses Linux system calls.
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
	"github.com/sHyanorn/vecindex/vec"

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

	Int8Codes   = "int8.codes"   // each row's int8 code (D036), one byte per value
	Int8Range   = "int8.range"   // the range of the int8 codes: every dimension's minimum, then every maximum, little-endian float32
	BinaryCodes = "binary.codes" // each row's binary code (D037), little-endian uint64 words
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
	// ConstantBits counts the dimensions whose binary bit is the same in
	// every row and so tells no row from another.
	ConstantBits int `json:"constant_bits"`
}

// Build writes the build directory out, which must not exist, for the BEIR
// dataset in data and the faiss flat vectors in vectors, whose rows must be
// the corpus's documents in order: the model's name, the BM25 index, the
// vectors and IDs, their int8 and binary codes, a graph for each level seed
// with the parameters of cfg, and Sums.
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
	if res.ConstantBits, err = writeCodes(out, vecs, dim); err != nil {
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

// writeCodes codes the rows of vecs, dim values each, as int8 and binary,
// the int8 range fitted on these rows, and writes the codes and the range.
// It returns the number of dimensions whose bit is constant over the rows.
func writeCodes(out string, vecs []float32, dim int) (int, error) {
	c, err := dense.Encode(vecs, dim)
	if err != nil {
		return 0, err
	}
	var rng []byte
	for _, v := range append(slices.Clone(c.Range.Min), c.Range.Max...) {
		rng = binary.LittleEndian.AppendUint32(rng, math.Float32bits(v))
	}
	bits := make([]byte, 0, 8*len(c.Bits))
	for _, w := range c.Bits {
		bits = binary.LittleEndian.AppendUint64(bits, w)
	}
	for name, b := range map[string][]byte{
		Int8Codes:   unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(c.Int8))), len(c.Int8)),
		Int8Range:   rng,
		BinaryCodes: bits,
	} {
		if err := os.WriteFile(filepath.Join(out, name), b, 0o644); err != nil { //nolint:gosec // data, not secrets
			return 0, err
		}
	}
	w := vec.Words(dim)
	constant := 0
	for j := range dim {
		word, bit := j/64, uint64(1)<<(j%64)
		first := c.Bits[word] & bit
		same := true
		for i := w; i < len(c.Bits) && same; i += w {
			same = c.Bits[i+word]&bit == first
		}
		if same {
			constant++
		}
	}
	return constant, nil
}

// Store is a build directory opened for serving with one of its graphs and
// one code.
type Store struct {
	BM25  *bm25.Index
	Dense *dense.Index // IDs in memory, vectors mapped
	Graph *hnsw.Index  // mapped
	Code  dense.Code
	Codes *dense.Codes // the codes of Code, mapped, and the int8 range; nil for float32
	maps  [][]byte
}

// Open opens dir's BM25 index, maps its vectors, which must be model's with
// dim values each, maps the graph of level seed seed and, for an int8 or
// binary code, that code's file. A directory that does not name its model
// is refused: two models of one dimension would otherwise serve each
// other's vectors without an error.
func Open(dir, model string, dim int, seed uint64, code dense.Code) (s *Store, err error) {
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
	s.Code = code
	if code != dense.Float32 {
		if s.Codes, err = s.openCodes(dir, code, len(ids), dim); err != nil {
			return s, err
		}
	}
	s.BM25, err = bm25.Open(filepath.Join(dir, BM25))
	return s, err
}

// openCodes reads the int8 range and maps the file of code, for n rows of
// dim values.
func (s *Store) openCodes(dir string, code dense.Code, n, dim int) (*dense.Codes, error) {
	rng, err := os.ReadFile(filepath.Join(dir, Int8Range))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("%s has no %s: it was built before the codes; build it again", dir, Int8Range)
	}
	if err != nil {
		return nil, err
	}
	if len(rng) != 8*dim {
		return nil, fmt.Errorf("%s: %d bytes, want %d for %d dimensions", Int8Range, len(rng), 8*dim, dim)
	}
	c := &dense.Codes{}
	for j := range dim {
		c.Range.Min = append(c.Range.Min, math.Float32frombits(binary.LittleEndian.Uint32(rng[4*j:])))
		c.Range.Max = append(c.Range.Max, math.Float32frombits(binary.LittleEndian.Uint32(rng[4*(dim+j):])))
	}
	name, size := Int8Codes, n*dim
	if code == dense.Binary {
		name, size = BinaryCodes, 8*n*vec.Words(dim)
	}
	raw, err := s.mapFile(filepath.Join(dir, name))
	if err != nil {
		return nil, err
	}
	if len(raw) != size {
		return nil, fmt.Errorf("%s: %d bytes, want %d for %d rows of %d", name, len(raw), size, n, dim)
	}
	// The mapping starts on a page boundary, so the words are aligned, and
	// the file is little-endian, as the CPUs this runs on.
	if code == dense.Binary {
		c.Bits = unsafe.Slice((*uint64)(unsafe.Pointer(&raw[0])), len(raw)/8)
	} else {
		c.Int8 = unsafe.Slice((*int8)(unsafe.Pointer(&raw[0])), len(raw))
	}
	return c, nil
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

// Files returns the paths of the files of dir that Open reads for the graph
// of level seed and code: the model's name, the IDs, the vectors, the
// graph, for an int8 or binary code the int8 range and the code's file, and
// every file of the BM25 index.
func Files(dir string, seed uint64, code dense.Code) ([]string, error) {
	names := []string{Model, IDs, Vectors, Graph(seed)}
	switch code {
	case dense.Float32:
	case dense.Int8:
		names = append(names, Int8Range, Int8Codes)
	case dense.Binary:
		names = append(names, Int8Range, BinaryCodes)
	default:
		return nil, fmt.Errorf("code %q", code)
	}
	out := make([]string, len(names))
	for i, n := range names {
		out[i] = filepath.Join(dir, n)
	}
	err := filepath.WalkDir(filepath.Join(dir, BM25), func(path string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			out = append(out, path)
		}
		return err
	})
	return out, err
}

// Bytes is the total size of Files: the bytes of its build that a process
// serving the graph of level seed with code reads, D045's measure of the
// memory a configuration serves.
func Bytes(dir string, seed uint64, code dense.Code) (int64, error) {
	files, err := Files(dir, seed, code)
	if err != nil {
		return 0, err
	}
	var total int64
	for _, f := range files {
		st, err := os.Stat(f)
		if err != nil {
			return 0, err
		}
		total += st.Size()
	}
	return total, nil
}
