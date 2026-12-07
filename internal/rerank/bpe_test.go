package rerank

import (
	"slices"
	"testing"
)

// TestSplitPattern checks splitPattern against GPT-2's pattern as Python's
// regex module 2026.11.9 splits these texts with findall.
func TestSplitPattern(t *testing.T) {
	for _, c := range []struct {
		text string
		want []string
	}{
		{"Hello, world!", []string{"Hello", ",", " world", "!"}},
		{"don't it's we'RE", []string{"don", "'t", " it", "'s", " we", "'", "RE"}},
		{"line one\n\nline two", []string{"line", " one", "\n", "\n", "line", " two"}},
		{"a  b", []string{"a", " ", " b"}},
		{"a \n\nb", []string{"a", " \n", "\n", "b"}},
		{"end \t ", []string{"end", " \t "}},
		{"pi 3.14159,x", []string{"pi", " 3", ".", "14159", ",", "x"}},
		{"x'y 'tis", []string{"x", "'", "y", " '", "tis"}},
		{"\u00a0no break\u3000space", []string{"\u00a0", "no", " break", "\u3000", "space"}},
		{"e\u0301 caf\u00e9 \U0001F600!", []string{"e", "\u0301", " caf\u00e9", " \U0001F600!"}},
	} {
		if got := splitPattern(c.text); !slices.Equal(got, c.want) {
			t.Errorf("splitPattern(%q) = %q, want %q", c.text, got, c.want)
		}
	}
}
