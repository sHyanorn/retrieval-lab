#!/usr/bin/env bash
# Builds NFCorpus's serving files from the BGE-base vectors in
# DENSE/vectors/nfcorpus, then writes the run of its test queries in each
# mode in process and over HTTP, from the text and, but for BM25, with the
# serving encoder's query vectors, and fails unless each pair of runs is
# equal byte for byte (SPEC §7, completion criterion 5). Needs bin/ built.
# usage: scripts/serve-check.sh DATA DENSE OUT
set -euo pipefail
data=${1:?usage: scripts/serve-check.sh DATA DENSE OUT}/nfcorpus
dense=${2:?usage: scripts/serve-check.sh DATA DENSE OUT}
out=${3:?usage: scripts/serve-check.sh DATA DENSE OUT}
port=${PORT:-18080}
rm -rf "$out"
mkdir -p "$out"
bin/build -data "$data" -vectors "$dense/vectors/nfcorpus" -model BAAI/bge-base-en-v1.5 -out "$out/build" -seeds 1 >"$out/build.json"
args=(-dir "$out/build" -model BAAI/bge-base-en-v1.5 -assets "$dense"
	-ort "$dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1"
	-ef 200 -dense-depth 100 -bm25-depth 1000)
bin/serve "${args[@]}" -data "$data" -write-queries "$out/queries"
bin/serve "${args[@]}" -addr "localhost:$port" 2>"$out/serve.log" &
pid=$!
trap 'kill $pid' EXIT
for i in $(seq 121); do
	curl -fs "localhost:$port/healthz" && break
	kill -0 $pid && [ "$i" -le 120 ] || { cat "$out/serve.log"; echo "serve-check: the server is not up" >&2; exit 1; }
	sleep 1
done
for run in hybrid-text hybrid-vector dense-text dense-vector bm25-text; do
	mode=${run%-*} vectors=()
	[ "${run#*-}" = vector ] && vectors=(-queries "$out/queries")
	bin/serve "${args[@]}" -data "$data" -mode "$mode" -k 100 "${vectors[@]}" -run "$out/$run.inprocess.run"
	bin/load -url "http://localhost:$port" -data "$data" -mode "$mode" -k 100 "${vectors[@]}" -check "$out/$run.http.run"
	cmp "$out/$run.inprocess.run" "$out/$run.http.run"
	echo "serve-check: $run: $(wc -l <"$out/$run.http.run") lines, the same over HTTP as in process"
done
