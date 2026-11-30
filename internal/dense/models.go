package dense

// Pooling is how a model turns its token vectors into one vector.
type Pooling int

const (
	CLS  Pooling = iota // the vector of the first token, [CLS]
	Mean                // the mean of every token's vector
)

// Model is a query encoder of the serving stage (D025, D030): the files of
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
	ONNXInt8        string // the int8 serving encoder (D025, D039)
}

// Models are the four models of SPEC §7, by their Hugging Face names.
// BGE-base runs the ONNX model of D009, the others onnx/model.onnx of their
// repositories at the study's revisions.
var Models = map[string]Model{
	"sentence-transformers/all-MiniLM-L6-v2": {
		"all-MiniLM-L6-v2/model.onnx", "all-MiniLM-L6-v2/tokenizer.json",
		[]string{"input_ids", "attention_mask"}, "token_embeddings", 384, Mean, "", 256,
		"all-MiniLM-L6-v2/model_int8.onnx",
	},
	"BAAI/bge-base-en-v1.5": {
		"bge-base-en-v1.5-optimized.onnx", "tokenizer.json",
		[]string{"input_ids"}, "last_hidden_state", Dim, CLS, QueryPrefix, 512,
		"bge-base-en-v1.5-optimized-int8.onnx",
	},
	"Snowflake/snowflake-arctic-embed-m-v1.5": {
		"snowflake-arctic-embed-m-v1.5/model.onnx", "snowflake-arctic-embed-m-v1.5/tokenizer.json",
		[]string{"input_ids", "attention_mask"}, "token_embeddings", 768, CLS, QueryPrefix, 512,
		"snowflake-arctic-embed-m-v1.5/model_int8.onnx",
	},
	"mixedbread-ai/mxbai-embed-large-v1": {
		"mxbai-embed-large-v1/model.onnx", "mxbai-embed-large-v1/tokenizer.json",
		[]string{"input_ids", "attention_mask", "token_type_ids"}, "last_hidden_state", 1024, CLS, QueryPrefix, 512,
		"mxbai-embed-large-v1/model_quantized.onnx",
	},
}

// Int8 is m with its int8 ONNX model in place of the float32 one: for MiniLM
// and BGE-base the float32 model quantized by encode/quantize.py, for Arctic
// and mxbai the int8 model of their repositories (D025, D039).
func (m Model) Int8() Model {
	m.ONNX = m.ONNXInt8
	return m
}

// Query is the text a serving encoder embeds for query q: the model's
// prefix, then q without the characters of Unicode category C but tab,
// newline and carriage return, which Hugging Face's BertNormalizer drops
// before the study's encoder sees the text and go-huggingface does not
// (D010, D030).
func (m Model) Query(q string) string { return m.Prefix + clean(q) }
