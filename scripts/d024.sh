#!/usr/bin/env bash
# The comparison of D024: the HNSW runs of M3 made again from one set of
# vectors on this machine, with the copy of internal/hnsw (COPY, a tree at
# 9195dc3) and with the vecindex module (MODULE, a tree of this repository).
# DATA holds the datasets, trec_eval and the dense assets
# (make data trec-eval dense-assets). MODULE's commands encode the documents
# and the test queries once, into DATA/dense/vectors and DATA/dense/queries,
# replacing what is there; both sides search those files, every run is
# checked against trec_eval, and MODULE's cmd/table writes both sides' HNSW
# tables. OUT receives the runs, timings and tables of each side, the SHA-256
# of the runs and of the vectors, and each side's build information. Fails
# if a side does not link the HNSW it should, or if a run differs between
# the sides.
# usage: scripts/d024.sh COPY MODULE DATA OUT [NAME...]   (default: scifact nfcorpus arguana)
set -euo pipefail
usage='usage: scripts/d024.sh COPY MODULE DATA OUT [NAME...]'
copy=$(cd "${1:?$usage}" && pwd)
module=$(cd "${2:?$usage}" && pwd)
data=$(cd "${3:?$usage}" && pwd)
out=${4:?$usage}
shift 4
names=("$@")
[ ${#names[@]} -gt 0 ] || names=(scifact nfcorpus arguana)
ort=$data/dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1
mkdir -p "$out/copy" "$out/module"
out=$(cd "$out" && pwd)
fail() { echo "d024: $*" >&2; exit 1; }

{ grep -m1 'model name' /proc/cpuinfo; nproc; go version; go env GOAMD64; } >"$out/machine.txt"

# Each side must link its own HNSW, or the comparison would hold by
# construction. go version -m lists modules only, so the packages are told
# apart by their symbols.
hnsw_copy=github.com/sHyanorn/retrieval-lab/internal/hnsw. hnsw_module=github.com/sHyanorn/vecindex/hnsw.
for side in copy module; do
	dir=$copy
	[ $side = copy ] || dir=$module
	make -C "$dir" build
	go version -m "$dir/bin/dense" >"$out/$side.buildinfo"
	go tool nm "$dir/bin/dense" >"$out/$side.nm"
	echo "$side: $(grep -c " $hnsw_copy" "$out/$side.nm" || :) symbols of $hnsw_copy, $(grep -c " $hnsw_module" "$out/$side.nm" || :) of $hnsw_module"
done
grep -q " $hnsw_copy" "$out/copy.nm" || fail "the copy side does not link $hnsw_copy"
! grep -q " $hnsw_module" "$out/copy.nm" || fail "the copy side links $hnsw_module"
! grep -q 'github.com/sHyanorn/vecindex' "$out/copy.buildinfo" || fail "the copy side depends on vecindex"
grep -q " $hnsw_module" "$out/module.nm" || fail "the module side does not link $hnsw_module"
! grep -q " $hnsw_copy" "$out/module.nm" || fail "the module side links $hnsw_copy"
grep -qP '^\tdep\tgithub.com/sHyanorn/vecindex\tv0.1.1\t' "$out/module.buildinfo" || fail "the module side does not depend on vecindex v0.1.1"
[ "$(sha256sum <"$copy/bin/dense")" != "$(sha256sum <"$module/bin/dense")" ] || fail "both sides built the same bin/dense"
rm "$out/copy.nm" "$out/module.nm"

: >"$out/vectors.sha256"
for n in "${names[@]}"; do
	"$module/bin/embed" -data "$data/$n" -out "$data/dense/vectors/$n" -model "$data/dense" -ort "$ort" >"$out/$n.embed.json"
	"$module/bin/dense" -data "$data/$n" -vectors "$data/dense/vectors/$n" -model "$data/dense" -ort "$ort" -write-queries "$data/dense/queries/$n"
	(cd "$data/dense" && sha256sum vectors/"$n"/index vectors/"$n"/docid queries/"$n"/index queries/"$n"/docid) >>"$out/vectors.sha256"
done

# The sides alternate within each dataset.
for n in "${names[@]}"; do
	for side in copy module; do
		dir=$copy
		[ $side = copy ] || dir=$module
		runs=$out/$side
		"$dir/bin/dense" -data "$data/$n" -vectors "$data/dense/vectors/$n" -queries "$data/dense/queries/$n" \
			-run "$runs/$n.bge.run" -ann "$runs/$n.bge-hnsw" >"$runs/$n.ann.json"
		for r in "$runs/$n.bge.run" "$runs/$n".bge-hnsw-ef*.run; do
			"$dir/scripts/check-eval.sh" "$data/trec_eval/trec_eval" "$dir/bin/eval" "$data/$n" "$r"
		done
	done
done
(cd "$data/dense" && sha256sum --quiet -c "$out/vectors.sha256")

# cmd/table -doc rewrites its file.
for side in copy module; do
	cp "$module/docs/BENCHMARKS.md" "$out/$side-BENCHMARKS.md"
	(cd "$module" && bin/table -ann -anchors results/anchors-bge.tsv -data "$data" -runs "$out/$side" -doc "$out/$side-BENCHMARKS.md")
	(cd "$out/$side" && sha256sum *.run) >"$out/$side.sha256"
done
diff "$out/copy.sha256" "$out/module.sha256" || fail "runs differ between the sides"
echo "d024: $(wc -l <"$out/copy.sha256") runs on each side, byte-identical"
