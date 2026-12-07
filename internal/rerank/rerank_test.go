package rerank

import (
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/go-huggingface/tokenizers/hftokenizer"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
)

// tolerance is the largest difference of a logit from the reference's that
// passes (D043).
const tolerance = 1e-3

var initOnce = sync.OnceValue(func() error { return dense.Init(os.Getenv("RL_ORT_LIB")) })

// modelDir returns RL_MODEL_DIR, which holds the files of Models, after
// loading ONNX Runtime from RL_ORT_LIB. Without them the test is skipped,
// or fails when RL_REQUIRE_MODEL is set.
func modelDir(t testing.TB) string {
	t.Helper()
	dir, lib := os.Getenv("RL_MODEL_DIR"), os.Getenv("RL_ORT_LIB")
	if dir == "" || lib == "" {
		if os.Getenv("RL_REQUIRE_MODEL") != "" {
			t.Fatal("RL_MODEL_DIR and RL_ORT_LIB must be set")
		}
		t.Skip("RL_MODEL_DIR or RL_ORT_LIB not set")
	}
	if err := initOnce(); err != nil {
		t.Fatal(err)
	}
	return dir
}

// tokensOnly reports whether RL_TOKENS_ONLY, a comma-separated list, names
// model name's base name: its tokens are checked from its tokenizer.json
// alone and its logits not, as CI checks gte (SPEC §4, Reranking, item 13).
func tokensOnly(name string) bool {
	return slices.Contains(strings.Split(os.Getenv("RL_TOKENS_ONLY"), ","), path.Base(name))
}

// TestFLOPs checks each model's closed form against the count of
// BENCHMARKS.md, Reranking protocol, Cost, summed position by position.
func TestFLOPs(t *testing.T) {
	count := func(n, layers, width, ffn, window int, global func(layer int) bool, ffnMaps, head int) int64 {
		var f int64
		for l := range layers {
			for i := range n {
				f += int64(2 * (4*width*width + ffnMaps*width*ffn))
				for j := range n {
					if global(l) || max(i-j, j-i) <= window {
						f += int64(4 * width)
					}
				}
			}
		}
		return f + int64(2*(head*head+head))
	}
	for _, n := range []int{1, 2, 64, 65, 66, 130, 383, 512} {
		if got, want := miniLMFLOPs(n), count(n, 6, 384, 1536, 0, func(int) bool { return true }, 2, 384); got != want {
			t.Errorf("MiniLM, %d tokens: %d FLOPs, counted %d", n, got, want)
		}
		if got, want := gteFLOPs(n), count(n, 22, 768, 1152, 64, func(l int) bool { return l%3 == 0 }, 3, 768); got != want {
			t.Errorf("gte, %d tokens: %d FLOPs, counted %d", n, got, want)
		}
	}
}

func TestLongestFirst(t *testing.T) {
	for _, c := range []struct{ n1, n2, limit, w1, w2 int }{
		{10, 20, 509, 10, 20},     // both fit
		{10, 600, 509, 10, 499},   // only the document is cut
		{600, 10, 509, 499, 10},   // only the query is cut
		{300, 400, 509, 254, 255}, // both cut, the shorter to half
		{400, 300, 509, 255, 254},
		{300, 300, 509, 254, 255}, // equal: the first to half
		{255, 600, 509, 254, 255}, // the shorter just over half
		{254, 600, 509, 254, 255}, // the shorter exactly half: kept
		{600, 700, 509, 254, 255}, // both over the limit
		{600, 700, 510, 255, 255},
	} {
		if g1, g2 := longestFirst(c.n1, c.n2, c.limit); g1 != c.w1 || g2 != c.w2 {
			t.Errorf("longestFirst(%d, %d, %d) = %d, %d, want %d, %d", c.n1, c.n2, c.limit, g1, g2, c.w1, c.w2)
		}
	}
}

// pythonSpace are the characters for which Python 3.13's str.isspace holds.
var pythonSpace = []rune{
	0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680,
	0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a,
	0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
}

func TestPySpace(t *testing.T) {
	for r := rune(0); r <= 0x10ffff; r++ {
		if got, want := pySpace(r), slices.Contains(pythonSpace, r); got != want {
			t.Errorf("pySpace(%U) = %v, want %v", r, got, want)
		}
	}
}

// TestTokenHash checks tokenHash against hashlib.sha256 of the same text,
// "101 7592 102\n0 0 0" and "50281 7592 50282".
func TestTokenHash(t *testing.T) {
	for _, c := range []struct {
		ids, types []int64
		want       string
	}{
		{[]int64{101, 7592, 102}, []int64{0, 0, 0}, "8706791a25b6a2825072e8cd8e290bb6d2bcbe213e77bee1913c22e5bf9d013c"},
		{[]int64{50281, 7592, 50282}, nil, "f2f2c00b750d6b50d51adb01677b074e7467b06aabb6de0dc07e6278a2338469"},
	} {
		if got := tokenHash(c.ids, c.types); got != c.want {
			t.Errorf("tokenHash(%v, %v) = %s, want %s", c.ids, c.types, got, c.want)
		}
	}
}

func TestDocText(t *testing.T) {
	for _, c := range []struct{ title, text, want string }{
		{"Title", "Text.", "Title Text."},
		{"", "Text.", "Text."},
		{"Title", "", "Title"},
		{"", "", ""},
		{"\x1c　 Title", "Text   \n\x1f", "Title Text"},
		{"\u200bTitle", "Text\u200b", "\u200bTitle Text\u200b"}, // U+200B is not white space
	} {
		if got := DocText(beir.Doc{Title: c.title, Text: c.text}); got != c.want {
			t.Errorf("DocText(%q, %q) = %q, want %q", c.title, c.text, got, c.want)
		}
	}
}

// example is one pair of encode/rerankref.py's output: its texts, for a
// pair of EXTRA, or the IDs of its query and document in the reference's
// dataset; the reference's tokens, or for a pair of a dataset their number
// and tokenHash; and its logit, if it was scored.
type example struct {
	Query        string   `json:"query"`
	Doc          string   `json:"doc"`
	Q            string   `json:"q"`
	D            string   `json:"d"`
	IDs          []int64  `json:"ids"`
	Types        []int64  `json:"types"`
	Tokens       int      `json:"tokens"`
	TokensSHA256 string   `json:"tokens_sha256"`
	Logit        *float64 `json:"logit"`
}

type reference struct {
	File      string
	Model     string    `json:"model"`
	Dataset   string    `json:"dataset"`
	HashTypes bool      `json:"hash_types"` // the hashes hold the token types
	Examples  []example `json:"examples"`
}

// tokenHash is encode/rerankref.py's token_hash: the SHA-256 of the token
// IDs in decimal separated by single spaces and, if types is not nil, a
// newline and the types in the same way.
func tokenHash(ids, types []int64) string {
	var b []byte
	for i, id := range ids {
		if i > 0 {
			b = append(b, ' ')
		}
		b = strconv.AppendInt(b, id, 10)
	}
	if types != nil {
		b = append(b, '\n')
		for i, ty := range types {
			if i > 0 {
				b = append(b, ' ')
			}
			b = strconv.AppendInt(b, ty, 10)
		}
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// sameTokens reports whether ids and types are the tokens of ex: equal to
// its sequences, or for a hashed pair of the same number and tokenHash.
func (ref reference) sameTokens(ex example, ids, types []int64) bool {
	if ex.TokensSHA256 == "" {
		return slices.Equal(ids, ex.IDs) && (ex.Types == nil || slices.Equal(types, ex.Types))
	}
	if !ref.HashTypes {
		types = nil
	}
	return len(ids) == ex.Tokens && tokenHash(ids, types) == ex.TokensSHA256
}

// testdata is the reference of model name in testdata, written by
// encode/rerankref.py with --extra alone.
func testdata(name string) string { return filepath.Join("testdata", path.Base(name)+".json") }

// datasetRefs holds the references of the datasets' pairs, written by
// encode/rerankref.py with --data and --run, hashed by --hash-file and
// compressed with gzip, so that they hold the tokens only as their number
// and tokenHash.
const datasetRefs = "../../results/rerank/reference"

var (
	refsMu   sync.Mutex
	refCache = map[string][]reference{}
)

// references reads the references of model name, once for every test: the
// one in testdata and, when RL_BEIR_DATA names the directory of the
// datasets, each one in datasetRefs whose dataset is there.
func references(t testing.TB, name string) []reference {
	t.Helper()
	refsMu.Lock()
	defer refsMu.Unlock()
	if r, ok := refCache[name]; ok {
		return r
	}
	r := readReferences(t, name)
	refCache[name] = r
	return r
}

func readReferences(t testing.TB, name string) []reference {
	t.Helper()
	refs := []reference{readReference(t, name, testdata(name))}
	root := os.Getenv("RL_BEIR_DATA")
	if root == "" {
		t.Log("RL_BEIR_DATA not set: the datasets' pairs are left out")
		return refs
	}
	files, err := filepath.Glob(filepath.Join(datasetRefs, path.Base(name)+".*.json.gz"))
	if err != nil || len(files) == 0 {
		t.Fatalf("%s holds no reference of %s", datasetRefs, name)
	}
	var missing []string
	for _, file := range files {
		dataset := strings.TrimSuffix(strings.TrimPrefix(filepath.Base(file), path.Base(name)+"."), ".json.gz")
		if _, err := os.Stat(filepath.Join(root, dataset)); err != nil {
			missing = append(missing, dataset)
			continue
		}
		refs = append(refs, readReference(t, name, file))
	}
	if missing != nil {
		t.Logf("not under RL_BEIR_DATA, left out: %s", strings.Join(missing, ", "))
	}
	return refs
}

// readReference reads one reference file of model name, compressed if its
// name ends in .gz. The pairs of a dataset get their texts from the dataset
// under RL_BEIR_DATA: the test query as it is, the document as DocText
// builds it.
func readReference(t testing.TB, name, file string) reference {
	t.Helper()
	f, err := os.Open(file)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // read-only
	var r io.Reader = f
	if strings.HasSuffix(file, ".gz") {
		z, err := gzip.NewReader(f)
		if err != nil {
			t.Fatal(err)
		}
		defer z.Close() //nolint:errcheck // read-only; Read reports a bad checksum
		r = z
	}
	ref := reference{File: file}
	if err := json.NewDecoder(r).Decode(&ref); err != nil {
		t.Fatalf("%s: %v", file, err)
	}
	if ref.Model != name {
		t.Fatalf("%s is of model %q", file, ref.Model)
	}
	for _, ex := range ref.Examples {
		if (ex.IDs == nil) == (ex.TokensSHA256 == "") {
			t.Fatalf("%s: query %s, document %q holds neither tokens nor their hash, or both", file, ex.Query, ex.Doc)
		}
	}
	if ref.Dataset != "" {
		fillTexts(t, &ref)
	}
	return ref
}

// fillTexts sets the texts of the dataset's pairs of ref.
func fillTexts(t testing.TB, ref *reference) {
	t.Helper()
	root := os.Getenv("RL_BEIR_DATA")
	if root == "" {
		t.Fatalf("%s pairs the dataset %s: RL_BEIR_DATA must name the directory of the datasets", ref.File, ref.Dataset)
	}
	dir := filepath.Join(root, ref.Dataset)
	queries, err := beir.TestQueries(dir)
	if err != nil {
		t.Fatal(err)
	}
	docs := map[string]string{}
	for _, ex := range ref.Examples {
		if ex.Doc != "" && ex.Q == "" {
			docs[ex.Doc] = ""
		}
	}
	err = beir.Corpus(dir, func(d beir.Doc) error {
		if _, ok := docs[d.ID]; ok {
			docs[d.ID] = DocText(d)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := range ref.Examples {
		ex := &ref.Examples[i]
		if ex.Q != "" || ex.D != "" {
			continue
		}
		q, ok := queries[ex.Query]
		if !ok {
			t.Fatalf("%s: query %s is not a test query of %s", ref.File, ex.Query, dir)
		}
		ex.Q, ex.D = q, docs[ex.Doc]
	}
}

type (
	pairFunc  = func(q, d string) ([]int64, []int64)
	logitFunc = func(ids, types []int64) (float32, error)
)

// outcome is how a scorer's pairs compare with the references.
type outcome struct {
	pairs, tokenDiffs, scored int
	worst                     float64 // the largest difference of a logit
	first                     string  // the first pair with other tokens
	differ                    []int   // the indexes of the pairs with other tokens
}

// compare builds every pair of refs with pair and, unless logit is nil,
// scores those the references scored.
func compare(t testing.TB, refs []reference, pair pairFunc, logit logitFunc) outcome {
	t.Helper()
	var o outcome
	for _, ref := range refs {
		for _, ex := range ref.Examples {
			ids, types := pair(ex.Q, ex.D)
			if !ref.sameTokens(ex, ids, types) {
				if o.tokenDiffs == 0 {
					o.first = fmt.Sprintf("%s, query %s, document %q: tokens %v types %v, want %v types %v, or %d tokens of hash %s", ref.File, ex.Query, ex.Doc, ids, types, ex.IDs, ex.Types, ex.Tokens, ex.TokensSHA256)
				}
				o.tokenDiffs++
				o.differ = append(o.differ, o.pairs)
			}
			o.pairs++
			if ex.Logit == nil || logit == nil {
				continue
			}
			v, err := logit(ids, types)
			if err != nil {
				t.Fatal(err)
			}
			o.scored++
			o.worst = max(o.worst, math.Abs(float64(v)-*ex.Logit))
		}
	}
	return o
}

var (
	scorersMu sync.Mutex
	scorers   = map[string]*Scorer{}
)

// open returns the scorer of model name, opened once for every test: gte's
// model takes seconds to load. The process's exit releases them.
func open(t testing.TB, name string) *Scorer {
	t.Helper()
	dir := modelDir(t)
	scorersMu.Lock()
	defer scorersMu.Unlock()
	if s, ok := scorers[name]; ok {
		return s
	}
	var s *Scorer
	if tokensOnly(name) {
		tok, err := Models[name].OpenTokenizer(dir)
		if err != nil {
			t.Fatal(err)
		}
		s = &Scorer{Tokenizer: *tok}
	} else {
		var err error
		if s, err = Models[name].Open(dir); err != nil {
			t.Fatal(err)
		}
	}
	scorers[name] = s
	return s
}

// TestReference checks each model against encode/rerankref.py's references,
// sentence-transformers' CrossEncoder on the CPU: the same tokens and token
// types for every pair, and every logit within tolerance.
func TestReference(t *testing.T) {
	for name := range Models {
		t.Run(path.Base(name), func(t *testing.T) {
			s := open(t, name)
			logit := s.Logit
			if tokensOnly(name) {
				logit = nil
				t.Log("RL_TOKENS_ONLY: tokens only")
			}
			for _, ref := range references(t, name) {
				o := compare(t, []reference{ref}, s.Pair, logit)
				if o.tokenDiffs > 0 || o.worst > tolerance {
					t.Errorf("%s: %d of %d pairs with other tokens; largest logit difference %.3g over %d; first: %s", ref.File, o.tokenDiffs, o.pairs, o.worst, o.scored, o.first)
				}
				t.Logf("%s: %d pairs, %d scored, largest logit difference %.3g", filepath.Base(ref.File), o.pairs, o.scored, o.worst)
			}
		})
	}
}

// TestBreaks requires each deliberately broken scorer to fail the reference
// in testdata: the tokens for a broken pair, a logit beyond tolerance for a
// broken score. A broken pair is also compared with the references of the
// datasets under RL_BEIR_DATA, whose tokens are hashed, and the breaks that
// change every pair must fail each of them.
func TestBreaks(t *testing.T) {
	minilm, gte := "cross-encoder/ms-marco-MiniLM-L6-v2", "Alibaba-NLP/gte-reranker-modernbert-base"
	both := []string{minilm, gte}
	docOnly := func(n1, _, limit int) (int, int) { return n1, max(limit-n1, 0) }
	for _, c := range []struct {
		name   string
		models []string
		tokens bool // the break must change tokens; else a logit
		every  bool // the break changes the tokens of every pair
		broken func(t *testing.T, s *Scorer) (pairFunc, logitFunc)
	}{
		{"document alone truncated", both, true, false, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			return func(q, d string) ([]int64, []int64) { return s.pair(q, d, docOnly) }, s.Logit
		}},
		{"token types all 0", []string{minilm}, true, true, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			return func(q, d string) ([]int64, []int64) {
				ids, types := s.Pair(q, d)
				return ids, make([]int64, len(types))
			}, s.Logit
		}},
		{"last [SEP] dropped", both, true, true, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			return func(q, d string) ([]int64, []int64) {
				ids, types := s.Pair(q, d)
				return ids[:len(ids)-1], types[:len(types)-1]
			}, s.Logit
		}},
		{"category C dropped", []string{gte}, true, false, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			b := *s
			b.clean = true
			return b.Pair, s.Logit
		}},
		{"go-huggingface's byte-level tokenizer", []string{gte}, true, false, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			tok, err := hftokenizer.NewFromFile(&api.Config{}, filepath.Join(os.Getenv("RL_MODEL_DIR"), Models[gte].Tokenizer))
			if err == nil {
				err = tok.With(api.EncodeOptions{AddSpecialTokens: false})
			}
			if err != nil {
				t.Fatal(err)
			}
			b := *s
			b.tok = tok
			return b.Pair, s.Logit
		}},
		{"category C kept", []string{minilm}, true, false, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			b := *s
			b.clean = false
			return b.Pair, s.Logit
		}},
		{"query and document swapped", both, false, false, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			return func(q, d string) ([]int64, []int64) { return s.Pair(d, q) }, s.Logit
		}},
		{"256 tokens", both, false, false, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			b := *s
			b.maxLen = 256
			return b.Pair, s.Logit
		}},
		{"sigmoid", both, false, false, func(t *testing.T, s *Scorer) (pairFunc, logitFunc) {
			return s.Pair, func(ids, types []int64) (float32, error) {
				v, err := s.Logit(ids, types)
				return float32(1 / (1 + math.Exp(-float64(v)))), err
			}
		}},
	} {
		for _, name := range c.models {
			t.Run(path.Base(name)+"/"+c.name, func(t *testing.T) {
				if !c.tokens && tokensOnly(name) {
					t.Skip("RL_TOKENS_ONLY: no logits")
				}
				pair, logit := c.broken(t, open(t, name))
				if c.tokens {
					logit = nil // a broken pair can exceed the model's 512 positions
				}
				o := compare(t, []reference{readReference(t, name, testdata(name))}, pair, logit)
				if c.tokens && o.tokenDiffs == 0 || !c.tokens && o.worst <= tolerance {
					t.Errorf("passes: %d of %d pairs with other tokens; largest logit difference %.3g", o.tokenDiffs, o.pairs, o.worst)
				}
				t.Logf("%d of %d pairs with other tokens %v; largest logit difference %.3g", o.tokenDiffs, o.pairs, o.differ, o.worst)
				if !c.tokens {
					return
				}
				for _, ref := range references(t, name)[1:] {
					o := compare(t, []reference{ref}, pair, nil)
					if c.every && o.tokenDiffs < o.pairs {
						t.Errorf("%s: only %d of %d pairs with other tokens", filepath.Base(ref.File), o.tokenDiffs, o.pairs)
					}
					t.Logf("%s: %d of %d pairs with other tokens", filepath.Base(ref.File), o.tokenDiffs, o.pairs)
				}
			})
		}
	}
}

// BenchmarkScore scores the pairs of the references in an order shuffled
// with a fixed seed, so that a short run samples them all, cycling through
// them on GOMAXPROCS goroutines, and reports tokens per second per
// goroutine.
func BenchmarkScore(b *testing.B) {
	for name := range Models {
		b.Run(path.Base(name), func(b *testing.B) {
			if tokensOnly(name) {
				b.Skip("RL_TOKENS_ONLY: no logits")
			}
			s := open(b, name)
			var pairs [][2]string
			for _, ref := range references(b, name) {
				for _, ex := range ref.Examples {
					pairs = append(pairs, [2]string{ex.Q, ex.D})
				}
			}
			r := rand.New(rand.NewPCG(1, 2))
			r.Shuffle(len(pairs), func(i, j int) { pairs[i], pairs[j] = pairs[j], pairs[i] })
			var next, tokens atomic.Int64
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					p := pairs[int(next.Add(1)-1)%len(pairs)]
					ids, types := s.Pair(p[0], p[1])
					if _, err := s.Logit(ids, types); err != nil {
						b.Error(err)
						return
					}
					tokens.Add(int64(len(ids)))
				}
			})
			sec := b.Elapsed().Seconds()
			b.ReportMetric(float64(tokens.Load())/sec/float64(runtime.GOMAXPROCS(0)), "tokens/s/thread")
			b.ReportMetric(float64(tokens.Load())/float64(b.N), "tokens/pair")
		})
	}
}
