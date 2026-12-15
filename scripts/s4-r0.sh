#!/usr/bin/env bash
# The job of round R0 (docs/BENCHMARKS.md, Rounds; D051), which
# scripts/s4-pod.sh runs as JOB=scripts/s4-r0.sh from the repository at COMMIT.
#
# It first writes S4_RESULTS/price.json from PRICE and R0's plan to
# S4_RESULTS/drive/r0.plan.json: FiQA's BM25 configuration alone, served
# from the query text on 8 vCPUs and loaded from 8, its C_inproc from a
# cmd/serve -times timing in the same plan over all its queries, its C_est
# from its calibration run, and the headroom against cmd/stub on 8 and 4 of
# the load generator's vCPUs at D048's rates. Then it builds every
# command into bin/ from the clean checkout (make build), so that cmd/drive
# records COMMIT; stops unless cmd/probe machine assigns the vCPUs and the
# cgroup's cpuset, from which cmd/drive takes its vCPUs, names the same
# vCPUs as this job may run on; fetches FiQA (scripts/data.sh); encodes its
# corpus with BGE-base (scripts/dense.sh, cmd/embed), since cmd/serve serves
# a directory of cmd/build, vectors and graph included; builds that
# directory with graph 1 alone; writes FiQA's BM25 run in process, which
# cmd/load checks each response against, and cmd/stub's queries; and runs
# cmd/drive on the plan, pinned to the probes' vCPU (cmd/probe exec), into
# S4_RESULTS/drive/r0. It exits with drive's status, 3 when R0 fails.
#
# Before cmd/embed it also rehearses three installs that R0 does not use:
# the other three serving encoders (SERVING=1 scripts/dense.sh), a Python
# 3.13 environment of encode/quantize-requirements.txt made with the uv in
# S4_TOOLS, and the int8 encoders (scripts/int8.sh), each given at most 15
# minutes. A failure of one of them does not stop the job or change its
# status: each one's output goes to S4_RESULTS/installs/NAME.log and its
# exit status, 124 or 137 when it was stopped, to
# S4_RESULTS/installs/status.tsv.
#
# Environment: S4_RESULTS and S4_TOOLS (scripts/s4-pod.sh); IMAGE, the pod's
# container image by name and digest, NAME@sha256:HEX; PRICE, the price file
# of cmd/table -serving as JSON, {"read_at": ..., "types": {"cpu3g":
# {"usd_per_vcpu_hour": ..., "memory_gb_per_vcpu": ...}, "cpu3c": ...,
# "cpu3m": ...}}; WORK (default /root), whose directory r0 holds FiQA, the
# models and the build; PLAN_ONLY=1 to write price.json and the plan alone.
# For a rehearsal on a smaller machine: SERVER_CPUS and LOAD_CPUS (default
# 8), HEADROOM_RATES (default D048's). The image needs python3, git, curl,
# make, a C compiler (cgo) and unzip.
set -euo pipefail
cd "$(dirname "$0")/.."
results=${S4_RESULTS:?S4_RESULTS is not set}
: "${PRICE:?PRICE is not set}"
printf %s "${IMAGE:-}" | grep -qxE '[A-Za-z0-9._/:+-]+@sha256:[0-9a-f]{64}' ||
	{ echo "IMAGE must be the image's name and digest, NAME@sha256:HEX"; exit 1; }
w=${WORK:-/root}/r0
bin=$PWD/bin
model=BAAI/bge-base-en-v1.5
data=$w/fiqa
build=$w/build
out=$results/drive/r0
plan=$results/drive/r0.plan.json
server=${SERVER_CPUS:-8}
load=${LOAD_CPUS:-8}
step() { echo "r0: $* at $(date -u +%FT%TZ)"; }
[ ! -e "$out" ] || { echo "$out exists: R0 has run on this volume"; exit 1; }
mkdir -p "$results/drive"
python3 - "$PRICE" "$results/price.json" <<'EOF'
import json, sys
try:
    p = json.loads(sys.argv[1])
    ok = bool(p["read_at"]) and all(p["types"][t][k] > 0 for t in ("cpu3g", "cpu3c", "cpu3m")
                                    for k in ("usd_per_vcpu_hour", "memory_gb_per_vcpu"))
except (ValueError, KeyError, TypeError):
    ok = False
if not ok:
    sys.exit("PRICE needs read_at and, for cpu3g, cpu3c and cpu3m, usd_per_vcpu_hour and memory_gb_per_vcpu")
with open(sys.argv[2], "w") as f:
    json.dump(p, f, indent=2)
    f.write("\n")
EOF
cat >"$plan" <<EOF
{
  "round": "R0",
  "out": "$out",
  "probe": "$bin/probe",
  "serve_bin": "$bin/serve",
  "load_bin": "$bin/load",
  "server_cpus": $server,
  "load_cpus": $load,
  "ceiling": 0,
  "image": "$IMAGE",
  "configs": [{
    "name": "fiqa-bm25",
    "groups": ["fiqa-bm25"],
    "serve": ["-dir", "$build", "-model", "$model", "-no-encoder", "-addr", "127.0.0.1:8080"],
    "load": ["-data", "$data", "-mode", "bm25", "-expect", "$results/fiqa/bm25.run"],
    "addr": "127.0.0.1:8080",
    "files": ["$build"],
    "times": "$out/timings/fiqa-bm25/times.jsonl",
    "slo_ms": 100
  }],
  "timings": [{
    "name": "fiqa-bm25",
    "serve": ["-dir", "$build", "-model", "$model", "-no-encoder", "-data", "$data", "-mode", "bm25",
      "-times", "$out/timings/fiqa-bm25/times.jsonl"]
  }],
  "headroom": {
    "stub_bin": "$bin/stub",
    "addr": "127.0.0.1:8081",
    "load": ["-mode", "dense", "-data", "$w/stub/data", "-queries", "$w/stub/vectors"],
    "load_cpus": [$load, $((load / 2))],
    "rates": [${HEADROOM_RATES:-}]
  },
  "r0": {"config": "fiqa-bm25"}
}
EOF
[ "${PLAN_ONLY:-0}" != 1 ] || exit 0
uv=${S4_TOOLS:?S4_TOOLS is not set}/uv-0.11.32/uv-x86_64-unknown-linux-gnu/uv
mkdir -p "$results/fiqa" "$results/installs"
step make build
make build
# cmd/drive runs pinned to the probes' vCPU and takes the pod's vCPUs from
# the cgroup's cpuset (pod.Machine in cmd/drive). With an empty or
# unreadable cpuset it stops after it has made its out directory, and with a
# cpuset other than the vCPUs this job may run on, which cmd/probe machine
# reads, its assignment may differ from the one whose probe vCPU it is
# pinned to here. This check stops the job before either.
step the vCPUs
cpu=$(bin/probe machine -server "$server" -load "$load" | python3 -c '
import json, sys
m = json.load(sys.stdin)
if "assignment_error" in m:
    sys.exit("cmd/probe machine: " + m["assignment_error"])
cpuset, cpus = m["machine"]["cgroup"]["cpuset"], m["machine"]["cpus"]
listed = []
try:  # as probe.ParseList reads a CPU list
    for part in cpuset.split(",") if cpuset.strip() else []:
        lo, dash, hi = part.partition("-")
        listed += range(int(lo), int(hi if dash else lo) + 1)
except ValueError:
    listed = []
if not listed or sorted(listed) != sorted(cpus):
    sys.exit(f"the cgroup cpuset {cpuset!r} is not the vCPUs {cpus} this job runs on, as cmd/drive needs")
print(m["assignment"]["probe"])')
step FiQA and the encoder
scripts/data.sh "$w" fiqa
scripts/dense.sh "$w/dense"
# rehearse NAME COMMAND...: runs an install that R0 rehearses for at most 15
# minutes, its output to installs/NAME.log and its exit status to
# installs/status.tsv.
: >"$results/installs/status.tsv"
rehearse() {
	local rc=0
	step "rehearsal $1"
	timeout --kill-after=30 900 "${@:2}" >"$results/installs/$1.log" 2>&1 || rc=$?
	printf '%s\t%s\n' "$1" "$rc" >>"$results/installs/status.tsv"
}
# uv keeps its cache and its Pythons where scripts/s4-setup.sh keeps them.
# The onnxruntime wheel is the one scripts/dense.sh downloaded and checked.
# timeout runs it in a new bash, which takes it and its variables from the
# environment.
quantize_env() {
	UV_CACHE_DIR=$S4_TOOLS/uv-cache UV_PYTHON_INSTALL_DIR=$S4_TOOLS/uv-python "$uv" venv --clear --python 3.13 "$w/quantize-env" &&
		grep -v '^onnxruntime==' encode/quantize-requirements.txt >"$w/quantize-requirements.txt" &&
		UV_CACHE_DIR=$S4_TOOLS/uv-cache "$uv" pip install --python "$w/quantize-env/bin/python" \
			-r "$w/quantize-requirements.txt" "$w/dense/onnxruntime-1.31.1-cp313-cp313-manylinux_2_28_x86_64.whl" &&
		"$uv" pip freeze --python "$w/quantize-env/bin/python"
}
rehearse serving env SERVING=1 scripts/dense.sh "$w/dense"
export -f quantize_env
export uv w S4_TOOLS
rehearse quantize-env bash -c quantize_env
rehearse int8 env PYTHON="$w/quantize-env/bin/python" scripts/int8.sh "$w/dense"
step encoding FiQA
bin/embed -data "$data" -out "$w/vectors" -model "$w/dense" \
	-ort "$w/dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1" >"$results/fiqa/embed.json"
step cmd/build
rm -rf "$build" "$w/stub"
bin/build -data "$data" -vectors "$w/vectors" -model "$model" -out "$build" -seeds 1 >"$results/fiqa/build.json"
bin/serve -dir "$build" -model "$model" -no-encoder -data "$data" -mode bm25 -run "$results/fiqa/bm25.run"
bin/stub -write "$w/stub"
step "cmd/drive on vCPU $cpu"
bin/probe exec -cpus "$cpu" -- "$bin/drive" -plan "$plan"
