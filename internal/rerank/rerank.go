// Package rerank scores (query, document) pairs with a cross-encoder on ONNX
// Runtime (D043): each side tokenized alone, the two cut to the model's
// length by Hugging Face's longest_first rule and joined by the pair
// template of the model's tokenizer.json, as sentence-transformers'
// CrossEncoder tokenizes a pair.
package rerank

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/go-huggingface/tokenizers/hftokenizer"
	ort "github.com/yalue/onnxruntime_go"

	"github.com/sHyanorn/retrieval-lab/internal/beir"
	"github.com/sHyanorn/retrieval-lab/internal/dense"
)

// Model is a cross-encoder: its ONNX model and tokenizer.json under the
// assets directory, the model's inputs, whether a text loses its characters
// of Unicode category C before it is tokenized, the most tokens a pair
// keeps, special tokens included, and its FLOPs for a pair of n tokens.
type Model struct {
	ONNX, Tokenizer string
	Inputs          []string
	Clean           bool
	MaxLen          int
	FLOPs           func(n int) int64
}

// Models are the two rerankers of D043 and D044, by their Hugging Face names.
// MiniLM's tokenizer normalises with BertNormalizer, which drops categories
// Cc, Cf and Co; go-huggingface drops only Cc (D010), so its texts are
// cleaned first. gte's normalises with NFC alone and keeps every character.
var Models = map[string]Model{
	"cross-encoder/ms-marco-MiniLM-L6-v2": {
		"ms-marco-MiniLM-L6-v2/model.onnx", "ms-marco-MiniLM-L6-v2/tokenizer.json",
		[]string{"input_ids", "attention_mask", "token_type_ids"}, true, 512, miniLMFLOPs,
	},
	"Alibaba-NLP/gte-reranker-modernbert-base": {
		"gte-reranker-modernbert-base/model.onnx", "gte-reranker-modernbert-base/tokenizer.json",
		[]string{"input_ids", "attention_mask"}, false, 512, gteFLOPs,
	},
}

// miniLMFLOPs is MiniLM's model FLOPs for a pair of n tokens, as
// BENCHMARKS.md, Reranking protocol, Cost, counts them: 6 layers of width
// 384 and feed-forward 1,536, every layer attending to all n tokens, and the
// pooler and classifier once.
func miniLMFLOPs(n int) int64 {
	x := int64(n)
	return 21_233_664*x + 9_216*x*x + 295_680
}

// gteFLOPs is gte's, counted alike: 22 layers of width 768 and gated
// feed-forward 1,152; 8 global layers attend to all n tokens and 14 local
// ones to the positions within 64 on either side, W(n) ordered pairs in all.
func gteFLOPs(n int) int64 {
	x := int64(n)
	w := x * x
	if n > 65 {
		w = 129*x - 4_160
	}
	return 220_594_176*x + 24_576*x*x + 43_008*w + 1_181_184
}

// DocText is the text a reranker reads for d: title, a space and text,
// without leading and trailing white space, as BEIR's rerank.py builds it
// with Python's str.strip.
func DocText(d beir.Doc) string { return strings.TrimFunc(d.Title+" "+d.Text, pySpace) }

// pySpace is Python's str.isspace for one character: Go's unicode.IsSpace
// and the separators U+001C to U+001F.
func pySpace(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f }

// piece is an item of a pair template: a special token's IDs, or the first
// (seq 0) or second (seq 1) text; typ is its token type.
type piece struct {
	ids []int64
	seq int
	typ int64
}

// Tokenizer builds a model's pairs. It is safe for concurrent use.
type Tokenizer struct {
	tok      interface{ Encode(string) []int }
	clean    bool
	maxLen   int
	template []piece
	special  int
}

// Scorer scores pairs with one model. It is safe for concurrent use; each
// call runs on one thread.
type Scorer struct {
	Tokenizer
	sess   *ort.DynamicAdvancedSession
	inputs []string
}

// OpenTokenizer reads model m's tokenizer.json from the directory of its
// files. A byte-level tokenizer is byteLevel, any other go-huggingface's.
func (m Model) OpenTokenizer(dir string) (*Tokenizer, error) {
	path := filepath.Join(dir, m.Tokenizer)
	template, preTokenizer, err := readTokenizer(path)
	if err != nil {
		return nil, err
	}
	t := &Tokenizer{clean: m.Clean, maxLen: m.MaxLen, template: template}
	for _, p := range template {
		t.special += len(p.ids)
	}
	if preTokenizer == "ByteLevel" {
		if t.tok, err = newByteLevel(path); err != nil {
			return nil, err
		}
		return t, nil
	}
	tok, err := hftokenizer.NewFromFile(&api.Config{}, path)
	if err != nil {
		return nil, err
	}
	if err := tok.With(api.EncodeOptions{AddSpecialTokens: false}); err != nil {
		return nil, err
	}
	t.tok = tok
	return t, nil
}

// Open loads model m from the directory of its files. ONNX Runtime must be
// loaded first (dense.Init).
func (m Model) Open(dir string) (*Scorer, error) {
	for _, name := range m.Inputs {
		if name != "input_ids" && name != "attention_mask" && name != "token_type_ids" {
			return nil, fmt.Errorf("model input %q is not one of input_ids, attention_mask, token_type_ids", name)
		}
	}
	t, err := m.OpenTokenizer(dir)
	if err != nil {
		return nil, err
	}
	s := &Scorer{Tokenizer: *t, inputs: m.Inputs}
	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, err
	}
	defer opts.Destroy() //nolint:errcheck // the session holds its own copy
	if err := opts.SetIntraOpNumThreads(1); err != nil {
		return nil, err
	}
	if err := opts.SetInterOpNumThreads(1); err != nil {
		return nil, err
	}
	if s.sess, err = ort.NewDynamicAdvancedSession(filepath.Join(dir, m.ONNX), m.Inputs, []string{"logits"}, opts); err != nil {
		return nil, err
	}
	return s, nil
}

// readTokenizer reads the pair template of a tokenizer.json's
// TemplateProcessing post-processor, which must hold the first text and
// then the second, and the type of its pre-tokenizer.
func readTokenizer(path string) ([]piece, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	type item struct {
		ID     string `json:"id"`
		TypeID int64  `json:"type_id"`
	}
	var tj struct {
		PreTokenizer struct {
			Type string `json:"type"`
		} `json:"pre_tokenizer"`
		PostProcessor struct {
			Type string `json:"type"`
			Pair []struct {
				SpecialToken *item `json:"SpecialToken"`
				Sequence     *item `json:"Sequence"`
			} `json:"pair"`
			SpecialTokens map[string]struct {
				IDs []int64 `json:"ids"`
			} `json:"special_tokens"`
		} `json:"post_processor"`
	}
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, "", fmt.Errorf("%s: %w", path, err)
	}
	pp := tj.PostProcessor
	if pp.Type != "TemplateProcessing" {
		return nil, "", fmt.Errorf("%s: post-processor %q, want TemplateProcessing", path, pp.Type)
	}
	var out []piece
	var seqs []string
	for _, it := range pp.Pair {
		switch {
		case it.SpecialToken != nil:
			st, ok := pp.SpecialTokens[it.SpecialToken.ID]
			if !ok || len(st.IDs) == 0 {
				return nil, "", fmt.Errorf("%s: special token %q has no IDs", path, it.SpecialToken.ID)
			}
			out = append(out, piece{ids: st.IDs, typ: it.SpecialToken.TypeID})
		case it.Sequence != nil:
			out = append(out, piece{seq: len(seqs), typ: it.Sequence.TypeID})
			seqs = append(seqs, it.Sequence.ID)
		}
	}
	if strings.Join(seqs, " ") != "A B" {
		return nil, "", fmt.Errorf("%s: pair template holds texts %v, want [A B]", path, seqs)
	}
	return out, tj.PreTokenizer.Type, nil
}

// Close releases the model.
func (s *Scorer) Close() error { return s.sess.Destroy() }

// Pair returns the model input for the query and the document: their token
// IDs and token types.
func (s *Tokenizer) Pair(query, doc string) (ids, types []int64) {
	return s.pair(query, doc, longestFirst)
}

func (s *Tokenizer) pair(query, doc string, cut func(n1, n2, limit int) (int, int)) (ids, types []int64) {
	side := [2][]int{s.encode(query), s.encode(doc)}
	n1, n2 := cut(len(side[0]), len(side[1]), s.maxLen-s.special)
	side[0], side[1] = side[0][:min(n1, len(side[0]))], side[1][:min(n2, len(side[1]))]
	for _, p := range s.template {
		if p.ids != nil {
			for _, id := range p.ids {
				ids, types = append(ids, id), append(types, p.typ)
			}
			continue
		}
		for _, id := range side[p.seq] {
			ids, types = append(ids, int64(id)), append(types, p.typ)
		}
	}
	return ids, types
}

func (s *Tokenizer) encode(text string) []int {
	if s.clean {
		text = dense.Clean(text)
	}
	return s.tok.Encode(text)
}

// longestFirst is the longest_first truncation of a pair of n1 and n2
// tokens to at most limit, as Hugging Face's tokenizers v0.23.3 computes it
// (tokenizers/src/utils/truncation.rs): when the shorter side fits in half
// the limit, the longer keeps limit minus the shorter; otherwise the shorter
// side, or the first of two equal ones, keeps limit / 2 and the other the
// rest.
func longestFirst(n1, n2, limit int) (int, int) {
	if n1+n2 <= limit {
		return n1, n2
	}
	// n1 becomes the shorter side; the longer side's length is not needed.
	swap := n1 > n2
	if swap {
		n1 = n2
	}
	n2 = max(n1, limit-n1)
	if n1+n2 > limit {
		n1 = limit / 2
		n2 = n1 + limit%2
	}
	if swap {
		n1, n2 = n2, n1
	}
	return n1, n2
}

// Score returns the model's logit for the query and the document.
func (s *Scorer) Score(query, doc string) (float32, error) {
	return s.Logit(s.Pair(query, doc))
}

// Logit runs the model on one pair's token IDs and types. The attention
// mask is all ones: one pair is never padded.
func (s *Scorer) Logit(ids, types []int64) (float32, error) {
	shape := ort.NewShape(1, int64(len(ids)))
	in := make([]ort.Value, len(s.inputs))
	defer func() {
		for _, v := range in {
			if v != nil {
				v.Destroy() //nolint:errcheck // the run's error is the one to report
			}
		}
	}()
	for i, name := range s.inputs {
		data := ids
		switch name {
		case "attention_mask":
			data = make([]int64, len(ids))
			for j := range data {
				data[j] = 1
			}
		case "token_type_ids":
			data = types
		}
		t, err := ort.NewTensor(shape, data)
		if err != nil {
			return 0, err
		}
		in[i] = t
	}
	out := []ort.Value{nil}
	if err := s.sess.Run(in, out); err != nil {
		return 0, err
	}
	defer out[0].Destroy() //nolint:errcheck // the value is read first
	l, ok := out[0].(*ort.Tensor[float32])
	if !ok || len(l.GetData()) != 1 {
		return 0, fmt.Errorf("model output is not a float32 [1, 1] tensor")
	}
	return l.GetData()[0], nil
}
