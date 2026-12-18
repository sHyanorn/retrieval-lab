#!/usr/bin/env bash
# Streams the study's step-5 runs (release study-files, step5-runs.tar.gz.001,
# 1,662,017,638 bytes) into DIR, keeping only BGE-base-en-v1.5's exact runs of
# the DATASETs and, with nq among them, NQ's BM25 run: the inputs of the
# hybrid that reranking reads (D041). The asset is checked against the
# release's manifest and each run against results/step5/runs.sha256; the
# seven datasets, the default, keep about 0.66 GB.
# usage: scripts/step5-runs.sh DIR [DATASET...]
set -euo pipefail
dir=${1:?usage: scripts/step5-runs.sh DIR [DATASET...]}
shift
sums=$(cd "$(dirname "$0")/.." && pwd)/results/step5/runs.sha256
url=https://github.com/sHyanorn/retrieval-lab/releases/download/study-files/step5-runs.tar.gz.001
want=d26b506c64e7901982095759dcf0a6c82bcc3a125bac1bd700ccb5c008489599
datasets=("$@")
[ $# -gt 0 ] || datasets=(arguana fiqa nfcorpus nq scidocs scifact trec-covid)
members=()
for d in "${datasets[@]}"; do
	members+=("runs/BAAI_bge-base-en-v1.5/$d.run")
	[ "$d" != nq ] || members+=(runs/bm25/nq.run)
done
mkdir -p "$dir"
cd "$dir"
rm -f asset.sha256
# The hash covers every byte: cat reads what tar leaves.
curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 "$url" |
	tee >(sha256sum >asset.sha256.part && mv asset.sha256.part asset.sha256) |
	{ tar -xzf - "${members[@]}"; cat >/dev/null; }
# The hash's subshell may finish after tar; it gets a minute.
for _ in $(seq 60); do [ -s asset.sha256 ] && break; sleep 1; done
[ "$(cut -d' ' -f1 asset.sha256)" = "$want" ] || { echo "step5-runs: asset SHA-256 $(cat asset.sha256), want $want" >&2; exit 1; }
for f in "${members[@]}"; do grep " $f\$" "$sums"; done | sha256sum -c -
