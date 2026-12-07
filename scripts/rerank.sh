#!/usr/bin/env bash
# Downloads into DIR what reranking needs (SPEC §4, Reranking, item 1): each
# reranker's onnx/model.onnx and tokenizer.json at its revision, and ONNX
# Runtime 1.31.1 as scripts/dense.sh unpacks it. Everything is checked
# against scripts/rerank.sha256. With TOKENIZER_ONLY=NAME, the model of the
# reranker whose directory is NAME is left out.
# usage: scripts/rerank.sh DIR
set -euo pipefail
dir=${1:?usage: scripts/rerank.sh DIR}
sums=$(cd "$(dirname "$0")" && pwd)/rerank.sha256
get() { [ -f "$2" ] || { curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 --max-time 1800 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
check() { grep " $1\$" "$sums" | sha256sum -c -; }
mkdir -p "$dir"
cd "$dir"
for m in cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a \
	Alibaba-NLP/gte-reranker-modernbert-base/resolve/f7481e6055501a30fb19d090657df9ec1f79ab2c; do
	b=$(basename "${m%/resolve/*}")
	mkdir -p "$b"
	get "https://huggingface.co/$m/tokenizer.json" "$b/tokenizer.json"
	check "$b/tokenizer.json"
	if [ "${TOKENIZER_ONLY:-}" != "$b" ]; then
		get "https://huggingface.co/$m/onnx/model.onnx" "$b/model.onnx"
		check "$b/model.onnx"
	fi
done
whl=onnxruntime-1.31.1-cp313-cp313-manylinux_2_28_x86_64.whl
get https://files.pythonhosted.org/packages/fc/0a/c887bcb84a9455b2723825381a77af38611a80f996f804e20fde5f671b63/$whl $whl
check $whl
[ -f onnxruntime-1.31.1.ok ] || { rm -rf onnxruntime-1.31.1 && unzip -q $whl onnxruntime/capi/libonnxruntime.so.1.31.1 -d onnxruntime-1.31.1 && touch onnxruntime-1.31.1.ok; }
