#!/usr/bin/env bash
# Puts the int8 serving encoders (D025, D039) into DIR, where scripts/dense.sh
# SERVING=1 put the float32 ones: Arctic's onnx/model_int8.onnx and mxbai's
# onnx/model_quantized.onnx from their repositories at the study's revisions,
# and MiniLM's and BGE-base's float32 models quantized by encode/quantize.py
# with PYTHON, a Python with encode/quantize-requirements.txt. Every file is
# checked against scripts/int8.sha256, in the order above, and the script
# stops at the first that has no line there or another SHA-256. A file that
# fails stays in DIR, and the next run checks it again without fetching or
# quantizing it: delete a file with another SHA-256 to have it made anew, and
# add the line of a file that has none.
# usage: PYTHON=python scripts/int8.sh DIR
set -euo pipefail
dir=${1:?usage: PYTHON=python scripts/int8.sh DIR}
here=$(cd "$(dirname "$0")" && pwd)
sums=$here/int8.sha256
get() { [ -f "$2" ] || { curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 --max-time 1800 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
check() { local l; l=$(grep " $1\$" "$sums") || { echo "int8.sh: $sums has no SHA-256 for $1" >&2; return 1; }; sha256sum -c - <<<"$l"; }
quantize() { [ -f "$2" ] || { "${PYTHON:?set PYTHON}" "$here/../encode/quantize.py" "$1" "$2.part.onnx" && mv "$2.part.onnx" "$2"; }; }
cd "$dir"
get https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5/resolve/97eab2e17fcb7ccb8bb94d6e547898fa1a6a0f47/onnx/model_int8.onnx snowflake-arctic-embed-m-v1.5/model_int8.onnx
get https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1/resolve/990580e27d329c7408b3741ecff85876e128e203/onnx/model_quantized.onnx mxbai-embed-large-v1/model_quantized.onnx
quantize all-MiniLM-L6-v2/model.onnx all-MiniLM-L6-v2/model_int8.onnx
quantize bge-base-en-v1.5-optimized.onnx bge-base-en-v1.5-optimized-int8.onnx
for f in snowflake-arctic-embed-m-v1.5/model_int8.onnx mxbai-embed-large-v1/model_quantized.onnx all-MiniLM-L6-v2/model_int8.onnx bge-base-en-v1.5-optimized-int8.onnx; do
	check "$f"
done
