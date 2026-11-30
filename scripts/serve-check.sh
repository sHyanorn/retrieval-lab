#!/usr/bin/env bash
# Builds NFCorpus's serving files from the BGE-base vectors in
# DENSE/vectors/nfcorpus, then writes the run of its test queries in each
# mode in process and over HTTP, from the text and, but for BM25, with the
# serving encoder's query vectors, and fails unless each pair of runs is
# equal byte for byte (SPEC §7, completion criterion 5). It does so with the
# graph search in float32 and, for the dense and hybrid modes, in int8 and
# binary (D038). Needs bin/ built.
# usage: scripts/serve-check.sh DATA DENSE OUT
set -euo pipefail
data=${1:?usage: scripts/serve-check.sh DATA DENSE OUT}/nfcorpus
dense=${2:?usage: scripts/serve-check.sh DATA DENSE OUT}
out=${3:?usage: scripts/serve-check.sh DATA DENSE OUT}
port=${PORT:-18080}
rm -rf "$out"
mkdir -p "$out"
bin/build -data "$data" -vectors "$dense/vectors/nfcorpus" -model BAAI/bge-base-en-v1.5 -out "$out/build" -seeds 1 >"$out/build.json"
base=(-dir "$out/build" -model BAAI/bge-base-en-v1.5 -assets "$dense"
	-ort "$dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1"
	-ef 200 -dense-depth 100 -bm25-depth 1000)
bin/serve "${base[@]}" -data "$data" -write-queries "$out/queries"
for code in float32 int8 binary; do
	args=("${base[@]}" -code "$code")
	bin/serve "${args[@]}" -addr "localhost:$port" 2>"$out/serve-$code.log" &
	pid=$!
	trap 'kill $pid' EXIT
	for i in $(seq 121); do
		curl -fs "localhost:$port/healthz" && break
		kill -0 $pid && [ "$i" -le 120 ] || { cat "$out/serve-$code.log"; echo "serve-check: the server is not up" >&2; exit 1; }
		sleep 1
	done
	runs=(hybrid-text hybrid-vector dense-text dense-vector)
	[ "$code" = float32 ] && runs+=(bm25-text)
	for run in "${runs[@]}"; do
		mode=${run%-*} vectors=() name=$code-$run
		[ "${run#*-}" = vector ] && vectors=(-queries "$out/queries")
		bin/serve "${args[@]}" -data "$data" -mode "$mode" -k 100 "${vectors[@]}" -run "$out/$name.inprocess.run"
		bin/load -url "http://localhost:$port" -data "$data" -mode "$mode" -k 100 "${vectors[@]}" -check "$out/$name.http.run"
		cmp "$out/$name.inprocess.run" "$out/$name.http.run"
		echo "serve-check: $name: $(wc -l <"$out/$name.http.run") lines, the same over HTTP as in process"
	done
	kill $pid
	wait $pid || true
	trap - EXIT
done
