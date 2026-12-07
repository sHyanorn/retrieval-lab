package rerank

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// byteLevel tokenizes text as Hugging Face's tokenizers v0.23.3 tokenizes it
// with a tokenizer.json whose normaliser is NFC, whose pre-tokenizer is
// ByteLevel with GPT-2's pattern and whose model is a byte-level BPE, as
// gte-reranker-modernbert-base's: added tokens split off first, those not
// normalised from the text as it is and the others after NFC
// (added_vocabulary.rs, extract_and_normalize); the rest split by the
// pattern (pre_tokenizers/byte_level.rs), mapped to GPT-2's byte
// characters and merged by rank (models/bpe/word.rs, merge_all).
// go-huggingface v0.4.30 splits byte-level text at spaces alone, without
// the pattern, and so tokenizes runs of newlines otherwise (D043).
type byteLevel struct {
	raw, normalized map[byte][]addedToken // by first byte, longest first
	vocab           map[string]int
	ranks           map[[2]string]int
}

type addedToken struct {
	content string
	id      int
	lstrip  bool
}

// newByteLevel reads a tokenizer.json of the kind byteLevel tokenizes and
// refuses any other.
func newByteLevel(path string) (*byteLevel, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var tj struct {
		AddedTokens []struct {
			ID         int    `json:"id"`
			Content    string `json:"content"`
			SingleWord bool   `json:"single_word"`
			Lstrip     bool   `json:"lstrip"`
			Rstrip     bool   `json:"rstrip"`
			Normalized bool   `json:"normalized"`
		} `json:"added_tokens"`
		Normalizer struct {
			Type string `json:"type"`
		} `json:"normalizer"`
		PreTokenizer struct {
			Type           string `json:"type"`
			AddPrefixSpace bool   `json:"add_prefix_space"`
			UseRegex       bool   `json:"use_regex"`
		} `json:"pre_tokenizer"`
		Model struct {
			Type                    string         `json:"type"`
			Dropout                 *float64       `json:"dropout"`
			UnkToken                *string        `json:"unk_token"`
			ContinuingSubwordPrefix *string        `json:"continuing_subword_prefix"`
			EndOfWordSuffix         *string        `json:"end_of_word_suffix"`
			FuseUnk                 bool           `json:"fuse_unk"`
			ByteFallback            bool           `json:"byte_fallback"`
			IgnoreMerges            bool           `json:"ignore_merges"`
			Vocab                   map[string]int `json:"vocab"`
			Merges                  [][2]string    `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	m, pt := tj.Model, tj.PreTokenizer
	if tj.Normalizer.Type != "NFC" || pt.Type != "ByteLevel" || pt.AddPrefixSpace || !pt.UseRegex ||
		m.Type != "BPE" || m.Dropout != nil || m.UnkToken != nil || m.ContinuingSubwordPrefix != nil ||
		m.EndOfWordSuffix != nil || m.FuseUnk || m.ByteFallback || m.IgnoreMerges {
		return nil, fmt.Errorf("%s: not an NFC, ByteLevel and plain BPE tokenizer", path)
	}
	b := &byteLevel{raw: map[byte][]addedToken{}, normalized: map[byte][]addedToken{}, vocab: m.Vocab, ranks: make(map[[2]string]int, len(m.Merges))}
	for _, a := range tj.AddedTokens {
		if a.SingleWord || a.Rstrip || a.Content == "" {
			return nil, fmt.Errorf("%s: added token %q is single_word, rstrip or empty", path, a.Content)
		}
		set := b.raw
		if a.Normalized {
			set = b.normalized
		}
		set[a.Content[0]] = append(set[a.Content[0]], addedToken{a.Content, a.ID, a.Lstrip})
	}
	for _, set := range []map[byte][]addedToken{b.raw, b.normalized} {
		for _, ts := range set {
			slices.SortStableFunc(ts, func(x, y addedToken) int { return len(y.content) - len(x.content) })
		}
	}
	for i, mg := range m.Merges {
		if _, ok := m.Vocab[mg[0]+mg[1]]; !ok {
			return nil, fmt.Errorf("%s: merge %d gives %q, which is not in the vocabulary", path, i, mg[0]+mg[1])
		}
		if _, ok := b.ranks[mg]; !ok {
			b.ranks[mg] = i
		}
	}
	return b, nil
}

// Encode returns the token IDs of text, without special tokens around it.
func (b *byteLevel) Encode(text string) []int {
	var ids []int
	for _, seg := range splitAdded(text, b.raw) {
		if seg.id >= 0 {
			ids = append(ids, seg.id)
			continue
		}
		for _, sub := range splitAdded(norm.NFC.String(seg.text), b.normalized) {
			if sub.id >= 0 {
				ids = append(ids, sub.id)
				continue
			}
			for _, piece := range splitPattern(sub.text) {
				ids = append(ids, b.bpe(piece)...)
			}
		}
	}
	return ids
}

// segment is a piece of text, or an added token's ID; id is -1 for text.
type segment struct {
	text string
	id   int
}

// splitAdded splits text at the added tokens of set, leftmost and then
// longest first, as Aho-Corasick's LeftmostLongest finds them. A token with
// lstrip takes the white space before it, back to the previous token.
func splitAdded(text string, set map[byte][]addedToken) []segment {
	var out []segment
	start := 0 // end of the previous added token
	for i := 0; i < len(text); {
		var hit *addedToken
		for j, a := range set[text[i]] {
			if strings.HasPrefix(text[i:], a.content) {
				hit = &set[text[i]][j]
				break
			}
		}
		if hit == nil {
			i++
			continue
		}
		left := i
		if hit.lstrip {
			left = max(len(strings.TrimRightFunc(text[:i], unicode.IsSpace)), start)
		}
		if left > start {
			out = append(out, segment{text[start:left], -1})
		}
		out = append(out, segment{"", hit.id})
		i += len(hit.content)
		start = i
	}
	if start < len(text) {
		out = append(out, segment{text[start:], -1})
	}
	return out
}

// splitPattern splits text as GPT-2's pattern,
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+,
// splits it: at each position the first alternative that matches, as
// long as it matches. \s is Unicode's White_Space, as unicode.IsSpace.
func splitPattern(text string) []string {
	rs := []rune(text)
	var out []string
	for i := 0; i < len(rs); {
		n := matchAt(rs, i)
		out = append(out, string(rs[i:i+n]))
		i += n
	}
	return out
}

func matchAt(rs []rune, i int) int {
	if rs[i] == '\'' {
		rest := string(rs[i+1 : min(i+3, len(rs))])
		for _, c := range []string{"s", "t", "re", "ve", "m", "ll", "d"} {
			if strings.HasPrefix(rest, c) {
				return 1 + len(c)
			}
		}
	}
	for _, class := range []func(rune) bool{unicode.IsLetter, unicode.IsNumber, isOther} {
		j := i
		if rs[j] == ' ' && j+1 < len(rs) && class(rs[j+1]) {
			j++
		}
		if !class(rs[j]) {
			continue
		}
		for j < len(rs) && class(rs[j]) {
			j++
		}
		return j - i
	}
	// rs[i] is white space: \s+(?!\S) keeps the last of a run that a
	// non-space follows for the next match, unless the run is one long.
	j := i
	for j < len(rs) && unicode.IsSpace(rs[j]) {
		j++
	}
	if j < len(rs) && j-i > 1 {
		j--
	}
	return j - i
}

func isOther(r rune) bool { return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) }

// bpe maps piece's bytes to GPT-2's byte characters and merges adjacent
// symbols, always the pair of lowest rank and, among equal ranks, the
// leftmost, until no pair has a rank. A byte whose character is not in the
// vocabulary is dropped, as models/bpe/model.rs's merge_word drops it in a
// model without an unknown token: gte's lacks the bytes C0, C1 and F5 to
// FF, which valid UTF-8 never holds.
func (b *byteLevel) bpe(piece string) []int {
	sym := make([]string, 0, len(piece))
	for i := range len(piece) {
		c := string(byteRune[piece[i]])
		if _, ok := b.vocab[c]; ok {
			sym = append(sym, c)
		}
	}
	for len(sym) > 1 {
		best, at := -1, -1
		for i := range len(sym) - 1 {
			if r, ok := b.ranks[[2]string{sym[i], sym[i+1]}]; ok && (best < 0 || r < best) {
				best, at = r, i
			}
		}
		if at < 0 {
			break
		}
		sym = slices.Replace(sym, at, at+2, sym[at]+sym[at+1])
	}
	ids := make([]int, len(sym))
	for i, s := range sym {
		ids[i] = b.vocab[s]
	}
	return ids
}

// byteRune is GPT-2's bytes_to_unicode: printable bytes stand for
// themselves, the others for the code points from 256 up, in byte order.
var byteRune = func() [256]rune {
	var t [256]rune
	n := 0
	for c := range 256 {
		if '!' <= c && c <= '~' || '¡' <= c && c <= '¬' || '®' <= c && c <= 'ÿ' {
			t[c] = rune(c)
		} else {
			t[c] = rune(256 + n)
			n++
		}
	}
	return t
}()
