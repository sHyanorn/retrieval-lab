#!/usr/bin/env bash
# The job of round G1 (D025, D063), which scripts/s4-pod.sh runs as
# JOB=scripts/s4-g1.sh from the repository at COMMIT.
#
# It encodes NQ's documents and test queries with the four models of SPEC §7
# on the pod's RTX 5090 by D025's command, and compares the SHA-256 of each
# vector file with the study's (results/step4/attempt-3/vectors.sha256).
# It first writes S4_RESULTS/plan.json. Then it records the GPU in gpu.txt;
# fetches NQ (scripts/data.sh) into VOL/s4/data; builds the encoder's
# environment as step 4 did (scripts/pod.sh) on uv's Python 3.13.18 and
# records it in env.json and freeze.txt; loads each model once on the CPU,
# which downloads and checks it; and builds cmd/agree. Then, for MiniLM,
# mxbai, BGE-base and Arctic in turn, it encodes the model into
# VOL/s4/vectors/nq/<slug> and hashes its four files. A docid file that
# differs from the study's fails G1 at once. A vector file that differs
# starts in the background the CPU encoding of NQ's test queries and first
# 10,000 documents, as scripts/reference.sh encodes SciFact's, into
# VOL/s4/G1/reference/<slug>, and its comparison by cmd/agree: documents,
# and queries with -all. A cosine below 0.9999 fails G1, and no later model
# is encoded. When every model is done and every comparison has ended, it
# writes the verdict: reference.sha256 when a reference ran, compare.tsv,
# vectors.sha256, which also goes to VOL/s4/vectors when G1 passes, and
# g1.json last. It exits 0 when G1 passes, 3 when it fails and 1 on an error,
# whatever status the failed command had; only a pass or a fail writes
# g1.json.
#
# A model whose VOL/s4/vectors/nq/<slug>.json exists is kept and hashed
# again; encode.py resumes a model after its last whole chunk; NQ counts as
# unpacked once VOL/s4/data/nq.ok exists. The job refuses to run when
# S4_RESULTS/g1.json exists. Nothing in it deletes vectors.
#
# Environment: S4_RESULTS and S4_TOOLS (scripts/s4-pod.sh), VOL being
# S4_RESULTS/../../..; IMAGE, the pod's container image by name and digest,
# NAME@sha256:HEX; WORK (default /root), whose directory g1 holds the
# environment, the models and cmd/agree; PLAN_ONLY=1 to write the plan
# alone. For a rehearsal, unset on the pod: MODELS (some of the four, in
# order), DEVICE (default cuda), LIMIT (the documents encoded; the reference
# then encodes at most as many), TORCH_INDEX (default the CUDA 13.2 index),
# G1_PYTHON (a Python whose environment is ready; nothing is installed) and
# STUDY_SUMS (default the study's file).
set -euo pipefail
cd "$(dirname "$0")/.."
results=${S4_RESULTS:?S4_RESULTS is not set}
printf %s "${IMAGE:-}" | grep -qxE '[A-Za-z0-9._/:+-]+@sha256:[0-9a-f]{64}' ||
	{ echo "IMAGE must be the image's name and digest, NAME@sha256:HEX"; exit 1; }
[ ! -e "$results/g1.json" ] || { echo "$results/g1.json exists: G1 has run on this volume"; exit 1; }
vol=$(realpath -m "$results/../../..")
data=$vol/s4/data
nq=$data/nq
vectors=$vol/s4/vectors
refs=$vol/s4/G1/reference
w=${WORK:-/root}/g1
device=${DEVICE:-cuda}
study=${STUDY_SUMS:-results/step4/attempt-3/vectors.sha256}
models=${MODELS:-sentence-transformers/all-MiniLM-L6-v2 mixedbread-ai/mxbai-embed-large-v1 BAAI/bge-base-en-v1.5 Snowflake/snowflake-arctic-embed-m-v1.5}
# NQ's documents (results/step4/attempt-3/summary.json) and the reference's.
docs=${LIMIT:-2681468}
reflimit=10000
[ -n "${LIMIT:-}" ] && [ "$LIMIT" -lt "$reflimit" ] && reflimit=$LIMIT
declare -A dim=([sentence-transformers/all-MiniLM-L6-v2]=384 [mixedbread-ai/mxbai-embed-large-v1]=1024
	[BAAI/bge-base-en-v1.5]=768 [Snowflake/snowflake-arctic-embed-m-v1.5]=768)
for m in $models; do
	[ -n "${dim[$m]:-}" ] || { echo "MODELS: $m is not one of the four models of G1"; exit 1; }
done
step() { echo "g1: $* at $(date -u +%FT%TZ)"; }
slug() { echo "${1//\//_}"; }
mkdir -p "$results"
python3 - "$results/plan.json" "$study" "$IMAGE" "$device" "${LIMIT:-}" "$reflimit" "$nq" "$vectors" "$refs" $models <<'EOF'
import json, sys
path, study, image, device, limit, reflimit, nq, vectors, refs, *models = sys.argv[1:]
with open("results/step4/attempt-3/summary.json", encoding="utf-8") as f:
    secs = {s["model"]: s["seconds"] for s in json.load(f)["steps"] if s["dataset"] == "nq"}
with open(study, encoding="utf-8") as f:
    sums = {ln.split()[1]: ln.split()[0] for ln in f if ln.strip()}
lines = []
for m in models:
    for name in ("index", "docid", "queries/index", "queries/docid"):
        p = f"nq/{m.replace('/', '_')}/{name}"
        if p not in sums:
            sys.exit(f"{study} has no line for {p}")
        lines.append(f"{sums[p]}  {p}")
enc = ["encode/encode.py", "--data", nq, "--device", device, "--batch", "128", "--chunk", "4096"]
plan = {
    "round": "G1",
    "image": image,
    "models": [{"model": m, "slug": m.replace("/", "_"), "step4_seconds": secs.get(m)} for m in models],
    "encode": enc + (["--limit", limit] if limit else []),
    "reference": ["encode/encode.py", "--data", nq, "--limit", reflimit, "--device", "cpu", "--chunk", "100"],
    "data": nq,
    "vectors": vectors + "/nq",
    "reference_dir": refs,
    "study_sums": study,
    "study": lines,
}
with open(path, "w", encoding="utf-8") as f:
    json.dump(plan, f, indent=2)
    f.write("\n")
EOF
[ "${PLAN_ONLY:-0}" != 1 ] || exit 0

# tree PID: PID and every process under it.
tree() {
	local c
	echo "$1"
	for c in $(grep -l "^PPid:[[:space:]]*$1\$" /proc/[0-9]*/status 2>/dev/null | cut -d/ -f3); do tree "$c"; done
}
# fail MESSAGE: an error, exit 1.
fail() {
	echo "g1: $* at $(date -u +%FT%TZ)"
	exit 1
}
# At exit, SIGTERM to every process under the job: the progress lines,
# encode.py and the CPU references with their comparisons. Only a verdict
# ends the job with 0 or 3, and a signal with 143; any other status, such as
# a command's own under set -e, becomes 1.
judged=
stop_all() {
	local rc=$? p
	if [ -z "$judged" ] && [ "$rc" != 1 ] && [ "$rc" != 143 ]; then
		echo "g1: a command failed with status $rc at $(date -u +%FT%TZ)"
		rc=1
	fi
	p=$(tree $$ | tail -n +2)
	[ -z "$p" ] || kill -TERM $p 2>/dev/null || true
	exit "$rc"
}
trap stop_all EXIT
trap 'echo "g1: stopped by a signal at $(date -u +%FT%TZ)"; exit 143' TERM INT HUP
export HF_HOME=$w/hf HF_HUB_DISABLE_PROGRESS_BARS=1
rm -rf "$w/status"
mkdir -p "$w/status" "$results/encode" "$results/sha256" "$results/agree" "$vectors/nq"

if [ "$device" = cuda ]; then
	step the GPU
	if command -v nvidia-smi >/dev/null; then
		nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >"$results/gpu.txt" ||
			fail "nvidia-smi failed"
		cat "$results/gpu.txt"
		gpu=$(head -1 "$results/gpu.txt" | cut -d, -f1)
		[ "$gpu" = "NVIDIA GeForce RTX 5090" ] || fail "the GPU is $gpu, not an NVIDIA GeForce RTX 5090"
	else
		# The environment's check below reads the card's name from torch.
		cat /proc/driver/nvidia/version >"$results/gpu.txt" || true
	fi
fi

step NQ
if [ ! -f "$data/nq.ok" ]; then
	[ -f "$data/nq.zip" ] && [ -d "$nq" ] && rm -rf "$nq" # perhaps unzipped in part
	scripts/data.sh "$data" nq || fail "scripts/data.sh failed"
	touch "$data/nq.ok"
fi

step "the encoder's environment"
if [ -n "${G1_PYTHON:-}" ]; then
	py=$G1_PYTHON
else
	uv=${S4_TOOLS:?S4_TOOLS is not set}/uv-0.11.32/uv-x86_64-unknown-linux-gnu/uv
	UV_CACHE_DIR=$S4_TOOLS/uv-cache UV_PYTHON_INSTALL_DIR=$S4_TOOLS/uv-python "$uv" venv --clear --seed --python 3.13.18 "$w/venv" ||
		fail "uv venv failed"
	py=$w/venv/bin/python
	# scripts/pod.sh's lines of step 4: torch 2.15.0 built for CUDA 13.2,
	# then the pinned packages.
	"$py" -m pip install -q --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}" torch==2.15.0 ||
		fail "installing torch failed"
	"$py" -m pip install -q -r encode/requirements.txt || fail "installing encode/requirements.txt failed"
fi
"$py" - "$device" >"$results/env.json" <<'EOF' || fail "the encoder's environment is not step 4's"
import json, platform, sys
import sentence_transformers, torch, transformers
device = sys.argv[1]
env = {"python": platform.python_version(), "executable": sys.executable, "torch": torch.__version__,
       "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
       "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__}
if device == "cuda":
    if torch.__version__ != "2.15.0+cu132" or not torch.cuda.is_available():
        sys.exit(f"torch {torch.__version__}, CUDA available {torch.cuda.is_available()}: not step 4's")
    env["device"] = torch.cuda.get_device_name()
    if env["device"] != "NVIDIA GeForce RTX 5090":
        sys.exit(f"the GPU is {env['device']}, not an NVIDIA GeForce RTX 5090")
elif not torch.__version__.startswith("2.15.0"):
    sys.exit(f"torch {torch.__version__}, not 2.15.0")
json.dump(env, sys.stdout, indent=2)
print()
EOF
cat "$results/env.json"
"$py" -m pip freeze >"$results/freeze.txt" || fail "pip freeze failed"

step the models
"$py" - $models <<'EOF' || fail "loading the models failed"
import sys, time
sys.path.insert(0, "encode")
import encode as E
for name in sys.argv[1:]:
    for attempt in range(3):  # the download may fail for a moment, as in encode/job.py
        try:
            E.load(name, "cpu")
            break
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001 - retried, then raised
            if attempt == 2:
                raise
            print(f"g1: loading {name} failed ({type(e).__name__}: {e}); again in 30 s", flush=True)
            time.sleep(30)
    print(f"g1: {name} loaded", flush=True)
EOF

step cmd/agree
go build -o "$w/agree" ./cmd/agree || fail "building cmd/agree failed"

# ticker MODEL SLUG: every 10 minutes, the documents in MODEL's vectors.part.
ticker() {
	local part=$vectors/nq/$2/vectors.part n
	while sleep 600; do
		n=0
		[ -f "$part" ] && n=$(($(stat -c %s "$part") / (4 * ${dim[$1]})))
		echo "g1: $1 $n of $docs documents at $(date -u +%FT%TZ)"
	done
}
# The references run on half the vCPUs, at nice 10, as step 4's ran beside
# its GPU encodings (encode/job.py).
threads=$(($(nproc) / 2))
threads=$((threads > 0 ? threads : 1))
# reference MODEL SLUG: the CPU vectors of NQ's test queries and first
# documents into VOL/s4/G1/reference/SLUG, unless done before, then
# cmd/agree against MODEL's vectors into S4_RESULTS/agree/SLUG.docs.json
# and SLUG.queries.json, beside the reference's summary. Returns 0 when no cosine is below 0.9999, 3 when
# one is, 1 on an error.
reference() {
	local d=$refs/$2 a=$results/agree/$2 rd=0 rq=0
	if [ ! -s "$d.json" ]; then
		mkdir -p "$refs" &&
			nice -n 10 env OMP_NUM_THREADS="$threads" "$py" encode/encode.py --model "$1" --data "$nq" --out "$d" \
				--limit "$reflimit" --device cpu --chunk 100 >"$d.json.part" &&
			mv "$d.json.part" "$d.json" || return 1
	fi
	cp "$d.json" "$a.reference.json" || return 1
	"$w/agree" -ref "$d" -vectors "$vectors/nq/$2" >"$a.docs.json" || rd=$?
	"$w/agree" -ref "$d/queries" -vectors "$vectors/nq/$2/queries" -all >"$a.queries.json" || rq=$?
	[ "$rd" -le 1 ] && [ "$rq" -le 1 ] || return 1
	echo "g1: $1 cosines: documents min $(grep -o '"Min":[^,]*' "$a.docs.json" | cut -d: -f2)," \
		"queries min $(grep -o '"Min":[^,]*' "$a.queries.json" | cut -d: -f2), $([ $((rd + rq)) = 0 ] && echo pass || echo FAIL)"
	[ $((rd + rq)) = 0 ] || return 3
}
# verdict: writes the verdict, g1.json last, and returns 0 when G1 passes,
# 3 when it fails.
verdict() {
	local m s rc=0
	step verdict
	: >"$results/reference.sha256"
	for m in $models; do
		s=$(slug "$m")
		[ ! -s "$refs/$s.json" ] || (cd "$refs" && sha256sum "$s/index" "$s/docid" "$s/queries/index" "$s/queries/docid") \
			>>"$results/reference.sha256" || fail "hashing the CPU reference of $m failed"
	done
	[ -s "$results/reference.sha256" ] || rm "$results/reference.sha256"
	python3 - "$results" "$study" "$vectors" $models <<'EOF' || rc=$?
import json, os, shutil, sys
results, study, vectors, *models = sys.argv[1:]


def sums(path):
    with open(path, encoding="utf-8") as f:
        return {ln.split()[1]: ln.split()[0] for ln in f if ln.strip()}


def load(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)


theirs, ours, out, reasons, not_done = sums(study), {}, {}, [], []
for m in models:
    s = m.replace("/", "_")
    if not os.path.exists(os.path.join(results, "sha256", s + ".sha256")):
        not_done.append(m)
        continue
    ours.update(sums(os.path.join(results, "sha256", s + ".sha256")))
    files = {f: {"study": theirs[f"nq/{s}/{f}"], "g1": ours[f"nq/{s}/{f}"]}
             for f in ("index", "docid", "queries/index", "queries/docid")}
    for f in files.values():
        f["equal"] = f["study"] == f["g1"]
    docs, queries = (load(os.path.join(results, "agree", f"{s}.{k}.json")) for k in ("docs", "queries"))
    agree = None
    if docs and queries:
        agree = {"docs": docs, "queries": queries, "pass": docs["Below9999"] == queries["Below9999"] == 0}
    reasons += [f"{m}: {f} differs from the study's" for f in ("docid", "queries/docid") if not files[f]["equal"]]
    if not (files["index"]["equal"] and files["queries/index"]["equal"]):
        if agree is None:
            reasons.append(f"{m}: its vectors differ and were not compared")
        elif not agree["pass"]:
            reasons.append(f"{m}: cosines below 0.9999 for {agree['docs']['Below9999']} documents and "
                           f"{agree['queries']['Below9999']} queries")
    enc = load(os.path.join(results, "encode", s + ".json"))
    out[m] = {"seconds": enc["seconds"], "resumed_after": enc["resumed_after"], "files": files, "agree": agree}
reasons += [f"{m}: not done" for m in not_done]
g1 = {"pass": not reasons, "reasons": reasons, "all_equal": not not_done and all(theirs[k] == v for k, v in ours.items()),
      "not_done": not_done, "models": out}
with open(os.path.join(results, "compare.tsv"), "w", encoding="utf-8") as f:
    f.write("file\tstudy\tg1\tequal\n")
    f.writelines(f"{k}\t{v}\t{ours[k]}\t{str(v == ours[k]).lower()}\n" for k, v in theirs.items() if k in ours)
with open(os.path.join(results, "vectors.sha256"), "w", encoding="utf-8") as f:
    f.writelines(f"{ours[k]}  {k}\n" for k in theirs if k in ours)
if g1["pass"]:
    shutil.copyfile(os.path.join(results, "vectors.sha256"), os.path.join(vectors, "vectors.sha256.part"))
    os.replace(os.path.join(vectors, "vectors.sha256.part"), os.path.join(vectors, "vectors.sha256"))
with open(os.path.join(results, "g1.json.part"), "w", encoding="utf-8") as f:
    json.dump(g1, f, indent=1)
    f.write("\n")
os.replace(os.path.join(results, "g1.json.part"), os.path.join(results, "g1.json"))
if g1["pass"]:
    print("g1: pass" + ("" if g1["all_equal"] else ", with vector files that differ from the study's"))
else:
    print("g1: FAIL: " + "; ".join(reasons))
sys.exit(0 if g1["pass"] else 3)
EOF
	case $rc in
	0 | 3) judged=1 ;;
	*) fail "writing the verdict failed ($rc)" ;;
	esac
	return "$rc"
}
# checks: ends the job when a comparison that has ended failed (verdict,
# exit 3) or could not run (exit 1).
checks() {
	local f rc
	for f in "$w"/status/*; do
		[ -e "$f" ] || continue
		rc=$(cat "$f")
		case $rc in
		0) ;;
		3) verdict || exit $? ;;
		*) fail "the CPU reference or comparison of ${f##*/} failed ($rc)" ;;
		esac
	done
}

refpids=()
for m in $models; do
	checks
	s=$(slug "$m")
	out=$vectors/nq/$s
	if [ -s "$out.json" ]; then
		echo "g1: $m kept"
	else
		step "encoding $m"
		ticker "$m" "$s" &
		tick=$!
		"$py" encode/encode.py --model "$m" --data "$nq" --out "$out" --device "$device" --batch 128 --chunk 4096 \
			${LIMIT:+--limit "$LIMIT"} >"$out.json.part" &
		rc=0
		wait $! || rc=$?
		{ kill -TERM $(tree $tick) && wait $tick; } 2>/dev/null || true
		[ "$rc" = 0 ] || fail "encode.py exited with $rc"
		mv "$out.json.part" "$out.json" || fail "keeping the summary of $m failed"
	fi
	cp "$out.json" "$results/encode/$s.json" || fail "copying the summary of $m failed"
	python3 -c 'import json, sys; print("g1: {model}: {docs} documents in {seconds} s, resumed after {resumed_after}".format(**json.load(open(sys.argv[1]))))' "$out.json"
	step "hashes of $m"
	(cd "$vectors" && sha256sum "nq/$s/index" "nq/$s/docid" "nq/$s/queries/index" "nq/$s/queries/docid") >"$results/sha256/$s.sha256" ||
		fail "hashing $m failed"
	differ=()
	while read -r sum path; do
		grep -qxF "$sum  $path" "$study" || differ+=("${path#nq/"$s"/}")
	done <"$results/sha256/$s.sha256"
	echo "g1: $m: ${#differ[@]} of 4 files differ from the study's${differ[*]:+: ${differ[*]}}"
	case " ${differ[*]} " in *" docid "* | *" queries/docid "*) verdict || exit $? ;; esac
	case " ${differ[*]} " in
	*" index "* | *" queries/index "*)
		step "CPU reference of $m"
		{
			rc=0
			reference "$m" "$s" || rc=$?
			echo "$rc" >"$w/$s.status" && mv "$w/$s.status" "$w/status/$s"
		} &
		refpids+=($!)
		;;
	esac
done
step "waiting for the checks"
for p in "${refpids[@]}"; do wait "$p" || true; done
checks
verdict
