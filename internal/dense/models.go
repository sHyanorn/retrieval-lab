package dense

// Pooling is how a model turns its token vectors into one vector.
type Pooling int

const (
	CLS  Pooling = iota // the vector of the first token, [CLS]
	Mean                // the mean of every token's vector
)

// Model is a query encoder of the serving stage (D025, D035): the files of
// its ONNX model and tokenizer under the assets directory (scripts/dense.sh),
// the model's input and output names, and the settings of encode/encode.py's
// MODELS, which the study encoded with.
type Model struct {
	ONNX, Tokenizer string
	Inputs          []string
	Output          string
	Dim             int
	Pooling         Pooling
	Prefix          string
	MaxLen          int
}

// Models are the four models of SPEC §7, by their Hugging Face names.
// BGE-base runs the ONNX model of D009, the others onnx/model.onnx of their
// repositories at the study's revisions.
var Models = map[string]Model{
	"sentence-transformers/all-MiniLM-L6-v2": {
		"all-MiniLM-L6-v2/model.onnx", "all-MiniLM-L6-v2/tokenizer.json",
		[]string{"input_ids", "attention_mask"}, "token_embeddings", 384, Mean, "", 256,
	},
	"BAAI/bge-base-en-v1.5": {
		"bge-base-en-v1.5-optimized.onnx", "tokenizer.json",
		[]string{"input_ids"}, "last_hidden_state", Dim, CLS, QueryPrefix, 512,
	},
	"Snowflake/snowflake-arctic-embed-m-v1.5": {
		"snowflake-arctic-embed-m-v1.5/model.onnx", "snowflake-arctic-embed-m-v1.5/tokenizer.json",
		[]string{"input_ids", "attention_mask"}, "token_embeddings", 768, CLS, QueryPrefix, 512,
	},
	"mixedbread-ai/mxbai-embed-large-v1": {
		"mxbai-embed-large-v1/model.onnx", "mxbai-embed-large-v1/tokenizer.json",
		[]string{"input_ids", "attention_mask", "token_type_ids"}, "last_hidden_state", 1024, CLS, QueryPrefix, 512,
	},
}

// Query is the text a serving encoder embeds for query q: the model's
// prefix, then q without the characters of Unicode category C but tab,
// newline and carriage return, which Hugging Face's BertNormalizer drops
// before the study's encoder sees the text and go-huggingface does not
// (D010, D035).
func (m Model) Query(q string) string { return m.Prefix + clean(q) }
