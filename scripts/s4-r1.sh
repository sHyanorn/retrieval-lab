#!/usr/bin/env bash
# The job of round R1 (docs/BENCHMARKS.md, Rounds; D064), which
# scripts/s4-pod.sh runs as JOB=scripts/s4-r1.sh from the repository at COMMIT.
#
# It first writes S4_RESULTS/price.json from PRICE and S4_RESULTS/plan.json.
# It stops unless G1 passed, which VOL/s4/vectors/vectors.sha256 shows
# (D063). Then, each step logged as "r1: <step> at <time>" and recorded in
# S4_RESULTS/steps.tsv: it builds every command into bin/ (make build) and
# checks the vCPUs as scripts/s4-r0.sh does; copies NQ and G1's vectors of
# the four models from the volume to the container disk and checks the
# vectors against vectors.sha256; makes the serving encoders as R0 did
# (scripts/dense.sh, SERVING=1 scripts/dense.sh, the quantizer's
# environment and scripts/int8.sh); writes NQ's test query vectors of both
# serving encoders of each model with cmd/serve -write-queries; and runs
# SPEC §7's completion criterion 4: cmd/agree -all against G1's query
# vectors, which stops the job with status 3 when a cosine is below 0.9999,
# before anything is built.
#
# The query vectors are copied to VOL/s4/R1 before criterion 4 runs. Then,
# each step over MiniLM, BGE-base, Arctic and mxbai in turn: cmd/build of
# every model with level seeds 1, 2 and 3 on 8 goroutines, nothing else
# running; every build directory copied to VOL/s4/R1, which R2 reads, and
# checked there by its SHA256SUMS; the quality grids of every model, both
# encoders each, with cmd/grid, one at a time, on every vCPU but the
# probes'; then, model by model, the selections of D021 and D045 with
# cmd/selection, each tier and code, run until they need no more timings:
# every timing they ask for runs through a timings-only plan of cmd/drive,
# one at a time on one thread, pinned to the first server vCPU. Then the
# in-process runs that cmd/load checks each response against, written to
# VOL/s4/R1/work, whose files' SHA-256 go to S4_RESULTS/work.sha256; the
# build directories and encoders read once into the page cache; and the
# round: R1's plan written from the selection files, its 16 configurations
# in the order of D064, run by cmd/drive with the deadline of
# scripts/s4-pod.sh. A selection with no configuration is listed, not run.
#
# Each timing's times.jsonl and each grid file are kept gzipped (gzip -9n)
# under S4_RESULTS, the raw files on the container disk alone. Nothing is
# deleted from the volume.
#
# Exit status: 0 when the round ran to its end; 3 when criterion 4 fails;
# 4 when a response's top 10 differed from the in-process one and cmd/drive
# stopped the round; 5 when cmd/drive skipped configurations for the time
# left; 1 on an error, whatever status the failed command had; 143 on a
# signal, when cmd/drive writes round.json with what it holds.
#
# Environment: S4_RESULTS, S4_TOOLS and S4_DEADLINE (scripts/s4-pod.sh),
# VOL being S4_RESULTS/../../..; IMAGE, the pod's container image by name
# and digest, NAME@sha256:HEX; PRICE as in scripts/s4-r0.sh; WORK (default
# /root), whose directory r1 holds NQ, the vectors, encoders, builds, grids
# and times; PLAN_ONLY=1 to write price.json and plan.json alone. For a
# rehearsal, unset on the pod: MODELS (some of the four, in order),
# SERVER_CPUS and LOAD_CPUS (default 8), HEADROOM_RATES (default D048's) and
# LOAD_ARGS (more arguments of every cmd/load run, such as shorter windows).
set -euo pipefail
cd "$(dirname "$0")/.."
results=${S4_RESULTS:?S4_RESULTS is not set}
: "${PRICE:?PRICE is not set}"
printf %s "${IMAGE:-}" | grep -qxE '[A-Za-z0-9._/:+-]+@sha256:[0-9a-f]{64}' ||
	{ echo "IMAGE must be the image's name and digest, NAME@sha256:HEX"; exit 1; }
for f in plan.json steps.tsv drive; do
	[ ! -e "$results/$f" ] || { echo "$results/$f exists: R1 has run on this volume"; exit 1; }
done
vol=$(realpath -m "$results/../../..")
keep=$vol/s4/R1
w=${WORK:-/root}/r1
bin=$PWD/bin
server=${SERVER_CPUS:-8}
load=${LOAD_CPUS:-8}
models=${MODELS:-sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-base-en-v1.5 Snowflake/snowflake-arctic-embed-m-v1.5 mixedbread-ai/mxbai-embed-large-v1}
ort=$w/dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1
for m in $models; do
	case $m in
	sentence-transformers/all-MiniLM-L6-v2 | BAAI/bge-base-en-v1.5 | Snowflake/snowflake-arctic-embed-m-v1.5 | mixedbread-ai/mxbai-embed-large-v1) ;;
	*) echo "MODELS: $m is not one of the four models of R1"; exit 1 ;;
	esac
done
slug() { echo "${1//\//_}"; }
mkdir -p "$results"
# r1py COMMAND ARG...: the job's Python. "plan" checks PRICE and writes
# price.json and plan.json; "timings" writes a timings-only plan of cmd/drive
# from selection's "need" lines; "round" writes the round's plan from the
# selection files; "expect" writes the in-process runs of the round's plan.
r1py() {
	python3 - "$@" <<'EOF'
import json, os, re, subprocess, sys

# The serving encoders' model files under the assets (internal/dense's Models).
ONNX = {"sentence-transformers/all-MiniLM-L6-v2": ("all-MiniLM-L6-v2/model.onnx", "all-MiniLM-L6-v2/model_int8.onnx"),
        "BAAI/bge-base-en-v1.5": ("bge-base-en-v1.5-optimized.onnx", "bge-base-en-v1.5-optimized-int8.onnx"),
        "Snowflake/snowflake-arctic-embed-m-v1.5": ("snowflake-arctic-embed-m-v1.5/model.onnx",
                                                    "snowflake-arctic-embed-m-v1.5/model_int8.onnx"),
        "mixedbread-ai/mxbai-embed-large-v1": ("mxbai-embed-large-v1/model.onnx", "mxbai-embed-large-v1/model_quantized.onnx")}
# The round's order (D064): the end-to-end configurations, then BGE-base's
# dense ones, then Arctic's, mxbai's and MiniLM's.
ORDER = ["BAAI/bge-base-en-v1.5", "Snowflake/snowflake-arctic-embed-m-v1.5", "mixedbread-ai/mxbai-embed-large-v1",
         "sentence-transformers/all-MiniLM-L6-v2"]
TIERS = [("dense", "float32"), ("dense", "int8"), ("dense", "binary"), ("hybrid", ""), ("e2e", "")]
CONFIG = re.compile(r"(float32|int8)-(float32|int8|binary)-ef([0-9]+)(?:-d([0-9]+)-b([0-9]+))?")
env = os.environ


def slug(m):
    return m.replace("/", "_")


def dump(path, v):
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(v, f, indent=2)
        f.write("\n")
    os.replace(path + ".part", path)


def drive_plan(out, configs, timings, headroom=None, deadline=0):
    b = env["bin"]
    p = {"round": "R1", "out": out, "probe": b + "/probe", "serve_bin": b + "/serve", "load_bin": b + "/load",
         "server_cpus": int(env["server"]), "load_cpus": int(env["load"]), "ceiling": 0, "image": env["IMAGE"],
         "configs": configs, "timings": timings}
    if headroom:
        p["headroom"] = headroom
    if deadline:
        p["deadline"] = deadline
    return p


def served(m, cfg):
    """cmd/serve's arguments of config string cfg of model m, and whether it is dense."""
    g = CONFIG.fullmatch(cfg)
    if not g:
        sys.exit(f"r1: cannot read configuration {cfg!r}")
    enc, code, ef, dd, bd = g.groups()
    w, s = env["w"], slug(m)
    args = ["-dir", f"{w}/build/{s}", "-model", m, "-seed", "1", "-encoder", enc, "-code", code, "-ef", ef]
    # The dense mode reads no depth, but cmd/serve wants ef at least the
    # dense depth, whose default is 100.
    args += ["-dense-depth", dd or ef] + (["-bm25-depth", bd] if dd else [])
    return args, dd is None


cmd, rest = sys.argv[1], sys.argv[2:]
w = env.get("w")
if cmd == "plan":
    price_path, plan_path = rest
    try:
        p = json.loads(env["PRICE"])
        ok = bool(p["read_at"]) and all(p["types"][t][k] > 0 for t in ("cpu3g", "cpu3c", "cpu3m")
                                        for k in ("usd_per_vcpu_hour", "memory_gb_per_vcpu"))
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        sys.exit("PRICE needs read_at and, for cpu3g, cpu3c and cpu3m, usd_per_vcpu_hour and memory_gb_per_vcpu")
    dump(price_path, p)
    models = env["models"].split()
    deadline = env.get("S4_DEADLINE", "")
    round_order = [f"{slug(m)}-e2e" for m in ORDER if m in models] + [
        f"{slug(m)}-dense-{c}" for m in ORDER if m in models for c in ("float32", "int8", "binary")]
    dump(plan_path, {
        "round": "R1", "image": env["IMAGE"],
        "models": [{"model": m, "slug": slug(m)} for m in models],
        "deadline": int(deadline) if deadline else None,
        "volume": env["vol"], "keep": env["keep"], "work": w,
        "inputs": {"data": env["vol"] + "/s4/data/nq", "vectors": env["vol"] + "/s4/vectors/nq",
                   "vectors_sha256": env["vol"] + "/s4/vectors/vectors.sha256"},
        "server_cpus": int(env["server"]), "load_cpus": int(env["load"]),
        "build": ["-seeds", "1,2,3", "-workers", "8"],
        "grid": "both encoders, one at a time, on every vCPU but the probes'",
        "selection": [{"tier": t, "code": c} for t, c in TIERS],
        "timing": ["-seed", "1", "-half", "A", "-passes", "5"],
        "round_order": round_order, "groups": {"a": "dense", "d": "e2e"}, "slo_ms": {"dense": 10, "e2e": 100},
        "rehearsal": {k: env[k] for k in ("MODELS", "SERVER_CPUS", "LOAD_CPUS", "HEADROOM_RATES", "LOAD_ARGS")
                      if env.get(k)},
    })
elif cmd == "timings":
    m, need_path, out, plan_path = rest
    timings, seen = [], []
    with open(need_path, encoding="utf-8") as f:
        for ln in f.read().splitlines():
            words = ln.split()
            if len(words) != 3 or words[0] != "need" or words[2] not in ("vector", "text"):
                sys.exit(f"r1: cannot read {ln!r}")
            if words[1:] not in seen:
                seen.append(words[1:])
    for cfg, kind in seen:
        args, is_dense = served(m, cfg)
        enc = args[args.index("-encoder") + 1]
        args += ["-data", f"{w}/nq", "-mode", "dense" if is_dense else "hybrid", "-half", "A", "-passes", "5",
                 "-times", "{dir}/times.jsonl"]
        if kind == "vector":
            args += ["-no-encoder", "-queries", f"{w}/queries/{slug(m)}/{enc}"]
        else:
            args += ["-assets", f"{w}/dense", "-ort", env["ort"]]
        timings.append({"name": cfg + (".text" if kind == "text" else ""), "serve": args})
    dump(plan_path, drive_plan(out, [], timings))
    for t in timings:
        print(t["name"])
elif cmd == "round":
    out, plan_path = rest
    models = env["models"].split()
    extra = env.get("LOAD_ARGS", "").split()
    configs, absent, port = [], [], 8100
    order = [(m, "e2e", "") for m in ORDER if m in models] + [
        (m, "dense", c) for m in ORDER if m in models for c in ("float32", "int8", "binary")]
    for m, tier, code in order:
        s = slug(m)
        sel_path = f"{env['results']}/sel/{s}-{tier}{'-' + code if code else ''}.json"
        with open(sel_path, encoding="utf-8") as f:
            sel = json.load(f)
        name = f"{s}-{tier}{'-' + code if code else ''}"
        if not sel.get("selected"):
            absent.append(name)
            continue
        port += 1
        args, is_dense = served(m, sel["selected"]["config"])
        enc = args[args.index("-encoder") + 1]
        expect = f"{env['keep']}/work/expect/{name}.run"
        files = [f"{w}/build/{s}"]
        if tier == "e2e":
            args += ["-assets", f"{w}/dense", "-ort", env["ort"]]
            load = ["-data", f"{w}/nq", "-mode", "hybrid", "-expect", expect]
            files.append(f"{w}/dense/{ONNX[m][enc == 'int8']}")
        else:
            args += ["-no-encoder"]
            load = ["-data", f"{w}/nq", "-mode", "dense", "-queries", f"{w}/queries/{s}/float32", "-expect", expect]
        configs.append({"name": name, "groups": ["d" if tier == "e2e" else "a"],
                        "serve": args + ["-addr", f"127.0.0.1:{port}"], "load": load + extra,
                        "addr": f"127.0.0.1:{port}", "files": files, "selection": sel_path,
                        "slo_ms": 100 if tier == "e2e" else 10})
    rates = [float(r) for r in env.get("HEADROOM_RATES", "").replace(",", " ").split()]
    headroom = {"stub_bin": env["bin"] + "/stub", "addr": "127.0.0.1:8099",
                "load": ["-mode", "dense", "-data", f"{w}/stub/data", "-queries", f"{w}/stub/vectors"] + extra,
                "load_cpus": [int(env["load"])], "rates": rates}
    dump(plan_path, drive_plan(out, configs, [], headroom, int(env["S4_DEADLINE"])))
    for a in absent:
        print(f"r1: {a}: the selection has no configuration; not in the round", flush=True)
elif cmd == "expect":
    plan_path, cpus = rest
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    procs = []
    for c in plan["configs"]:
        args = c["serve"][: c["serve"].index("-addr")]
        load = c["load"]
        mode = load[load.index("-mode") + 1]
        args += ["-data", f"{w}/nq", "-mode", mode, "-run", load[load.index("-expect") + 1]]
        if "-queries" in load:
            args += ["-queries", load[load.index("-queries") + 1]]
        procs.append((c["name"], subprocess.Popen([env["bin"] + "/probe", "exec", "-cpus", cpus, "--", env["bin"] + "/serve"]
                                                  + args)))
    bad = [n for n, p in procs if p.wait() != 0]
    if bad:
        sys.exit("r1: the in-process runs of " + ", ".join(bad) + " failed")
else:
    sys.exit(f"r1py: {cmd}?")
EOF
}
export bin w vol keep results server load models ort
export IMAGE PRICE MODELS="${MODELS:-}" SERVER_CPUS="${SERVER_CPUS:-}" LOAD_CPUS="${LOAD_CPUS:-}" \
	HEADROOM_RATES="${HEADROOM_RATES:-}" LOAD_ARGS="${LOAD_ARGS:-}"
r1py plan "$results/price.json" "$results/plan.json"
[ "${PLAN_ONLY:-0}" != 1 ] || exit 0

: "${S4_DEADLINE:?S4_DEADLINE is not set}"
uv=${S4_TOOLS:?S4_TOOLS is not set}/uv-0.11.32/uv-x86_64-unknown-linux-gnu/uv
# tree PID: PID and every process under it.
tree() {
	local c
	echo "$1"
	for c in $(grep -l "^PPid:[[:space:]]*$1\$" /proc/[0-9]*/status 2>/dev/null | cut -d/ -f3); do tree "$c"; done
}
alive() { [ -r "/proc/$1/status" ] && ! grep -q '^State:[[:space:]]*Z' "/proc/$1/status" 2>/dev/null; }
# step NAME: ends the step that runs, in steps.tsv, and begins NAME.
cur=
began=
step() {
	local now
	now=$(date -u +%FT%TZ)
	[ -z "$cur" ] || printf '%s\t%s\t%s\t0\n' "$cur" "$began" "$now" >>"$results/steps.tsv"
	cur=$* began=$now
	echo "r1: $* at $now"
}
# fail MESSAGE: an error, exit 1.
fail() {
	echo "r1: $* at $(date -u +%FT%TZ)"
	exit 1
}
# bg COMMAND...: runs COMMAND in the background and waits for it, so that a
# signal reaches the trap at once.
bgpid=
bg() {
	"$@" &
	bgpid=$!
	wait "$bgpid"
}
# At exit, SIGTERM to every process under the job; cmd/drive then writes
# round.json, which it is given 30 s for. Only a verdict ends the job with
# 0, 3, 4 or 5, and a signal with 143; any other status, such as a
# command's own under set -e, becomes 1.
judged=
stop_all() {
	local rc=$? p i
	if [ -z "$judged" ] && [ "$rc" != 1 ] && [ "$rc" != 143 ]; then
		echo "r1: a command failed with status $rc at $(date -u +%FT%TZ)"
		rc=1
	fi
	[ -z "$cur" ] || printf '%s\t%s\t%s\t%s\n' "$cur" "$began" "$(date -u +%FT%TZ)" "$rc" >>"$results/steps.tsv"
	p=$(tree $$ | tail -n +2)
	[ -z "$p" ] || kill -TERM $p 2>/dev/null || true
	for i in $(seq 30); do
		[ -n "$bgpid" ] && alive "$bgpid" || break
		sleep 1
	done
	exit "$rc"
}
trap stop_all EXIT
trap 'echo "r1: stopped by a signal at $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

[ -f "$vol/s4/vectors/vectors.sha256" ] || fail "$vol/s4/vectors/vectors.sha256 is missing: G1 has not passed (D063)"
for d in "$keep/build" "$keep/work"; do
	[ ! -e "$d" ] || fail "$d exists: R1 has run on this volume"
done
mkdir -p "$results/installs" "$results/agree" "$results/build" "$results/grid" "$results/sel" "$results/drive" \
	"$keep/build" "$keep/work/queries" "$keep/work/expect"

step make build
make build
# cmd/drive runs pinned to the probes' vCPU and takes the pod's vCPUs from
# the cgroup's cpuset; the check of scripts/s4-r0.sh. The other vCPUs run
# the grids and the jobs that time nothing.
step vCPUs
read -r probe others < <(bin/probe machine -server "$server" -load "$load" | python3 -c '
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
p = m["assignment"]["probe"]
print(p, ",".join(str(c) for c in sorted(cpus) if c != p))') || fail "the vCPUs cannot be assigned"
echo "r1: probes' vCPU $probe; grids and untimed jobs on $others"

step inputs
[ -f "$vol/s4/data/nq.ok" ] || fail "$vol/s4/data/nq.ok is missing"
rm -rf "$w/nq" "$w/vectors"
mkdir -p "$w/vectors/nq" "$w/build" "$w/grid"
bg cp -a "$vol/s4/data/nq" "$w/nq" || fail "copying NQ failed"
pids=()
for m in $models; do
	s=$(slug "$m")
	[ "$(grep -c " nq/$s/" "$vol/s4/vectors/vectors.sha256")" = 4 ] || fail "vectors.sha256 has not the four files of $m"
	(cp -a "$vol/s4/vectors/nq/$s" "$w/vectors/nq/" && cd "$w/vectors" &&
		grep " nq/$s/" "$vol/s4/vectors/vectors.sha256" | sha256sum -c --quiet -) &
	pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail "copying or checking G1's vectors failed"; done

# The encoders as R0 made them, each given at most 15 minutes; R1 needs
# every one. Each one's output goes to installs/NAME.log, its status to
# installs/status.tsv.
step assets
: >"$results/installs/status.tsv"
install() {
	local rc=0
	echo "r1: install $1"
	timeout --kill-after=30 900 "${@:2}" >"$results/installs/$1.log" 2>&1 || rc=$?
	printf '%s\t%s\n' "$1" "$rc" >>"$results/installs/status.tsv"
	[ "$rc" = 0 ] || fail "installing $1 failed ($rc): installs/$1.log"
}
quantize_env() {
	UV_CACHE_DIR=$S4_TOOLS/uv-cache UV_PYTHON_INSTALL_DIR=$S4_TOOLS/uv-python "$uv" venv --clear --python 3.13 "$w/quantize-env" &&
		grep -v '^onnxruntime==' encode/quantize-requirements.txt >"$w/quantize-requirements.txt" &&
		UV_CACHE_DIR=$S4_TOOLS/uv-cache "$uv" pip install --python "$w/quantize-env/bin/python" \
			-r "$w/quantize-requirements.txt" "$w/dense/onnxruntime-1.31.1-cp313-cp313-manylinux_2_28_x86_64.whl" &&
		"$uv" pip freeze --python "$w/quantize-env/bin/python"
}
export -f quantize_env
export uv S4_TOOLS
install dense scripts/dense.sh "$w/dense"
install serving env SERVING=1 scripts/dense.sh "$w/dense"
install quantize-env bash -c quantize_env
install int8 env PYTHON="$w/quantize-env/bin/python" scripts/int8.sh "$w/dense"

step query vectors
rm -rf "$w/queries"
pids=()
for m in $models; do
	s=$(slug "$m")
	for e in float32 int8; do
		mkdir -p "$w/queries/$s"
		bin/probe exec -cpus "$others" -- bin/serve -write-queries "$w/queries/$s/$e" -model "$m" -assets "$w/dense" \
			-ort "$ort" -data "$w/nq" -encoder "$e" &
		pids+=($!)
	done
done
for p in "${pids[@]}"; do wait "$p" || fail "writing the query vectors failed"; done

# The query vectors go to the volume first, kept whatever criterion 4 finds.
cp -a "$w/queries/." "$keep/work/queries/"

# SPEC §7, completion criterion 4: the serving encoders' query vectors on
# this CPU against G1's GPU query vectors.
step criterion 4
below=()
for m in $models; do
	s=$(slug "$m")
	rc=0
	bin/agree -ref "$w/vectors/nq/$s/queries" -vectors "$w/queries/$s/float32" -all >"$results/agree/$s.json" || rc=$?
	case $rc in
	0) ;;
	1) below+=("$m") ;;
	*) fail "cmd/agree on $m exited with $rc" ;;
	esac
	echo "r1: $m: query cosines min $(grep -o '"Min":[^,]*' "$results/agree/$s.json" | cut -d: -f2)"
done
if [ ${#below[@]} -gt 0 ]; then
	echo "r1: criterion 4 fails: ${below[*]} at $(date -u +%FT%TZ)"
	judged=1
	exit 3
fi

for m in $models; do
	s=$(slug "$m")
	step build "$m"
	rm -rf "$w/build/$s"
	bg bin/build -data "$w/nq" -vectors "$w/vectors/nq/$s" -model "$m" -out "$w/build/$s" -seeds 1,2,3 -workers 8 \
		>"$results/build/$s.json" || fail "cmd/build of $m failed"
	cp "$w/build/$s/SHA256SUMS" "$results/build/$s.sha256"
done
step keep
for m in $models; do
	s=$(slug "$m")
	bg cp -a "$w/build/$s" "$keep/build/$s" || fail "copying the build of $m to the volume failed"
	(cd "$keep/build/$s" && sha256sum -c --quiet SHA256SUMS) || fail "the build of $m on the volume differs"
done

# The grids, one at a time, nothing timed alongside (D064).
for m in $models; do
	s=$(slug "$m")
	for e in float32 int8; do
		step grid "$m" "$e"
		q=()
		[ "$e" = float32 ] || q=(-queries "$w/queries/$s/int8" -encoder int8)
		bg bin/probe exec -cpus "$others" -- bin/grid -dir "$w/build/$s" -model "$m" -data "$w/nq" \
			-reference "$w/queries/$s/float32" "${q[@]}" -out "$w/grid/$s" || fail "cmd/grid of $m, $e encoder, failed"
	done
done
step grids kept
for m in $models; do mkdir -p "$results/grid/$(slug "$m")"; done
(cd "$w/grid" && find . -type f -print0 | xargs -0 -r -P "$(nproc)" -I{} sh -c 'gzip -9n -c "$1" >"$2/$1.gz"' _ {} "$results/grid") ||
	fail "keeping the grids failed"

# Selections (D021, D045): each tier until it needs no timing, at most
# three times; each pass's timings run in one timings-only plan of cmd/drive.
for m in $models; do
	s=$(slug "$m")
	mkdir -p "$w/times/$s"
	declare -A done_=()
	for pass in 1 2 3; do
		step selection "$m" pass "$pass"
		: >"$w/need"
		for t in dense:float32 dense:int8 dense:binary hybrid: e2e:; do
			tier=${t%:*} code=${t#*:}
			[ -z "${done_[$t]:-}" ] || continue
			rc=0
			bin/selection -grid "$w/grid/$s" -times "$w/times/$s" -dir "$w/build/$s" -model "$m" -assets "$w/dense" \
				-tier "$tier" ${code:+-code "$code"} -out "$results/sel/$s-$tier${code:+-$code}.json" >"$w/sel.out" || rc=$?
			case $rc in
			0) done_[$t]=1 ;;
			3) grep '^need ' "$w/sel.out" >>"$w/need" || fail "selection $tier $code of $m exited with 3 and no need line" ;;
			*) fail "selection $tier $code of $m exited with $rc" ;;
			esac
		done
		[ -s "$w/need" ] || break
		[ "$pass" != 3 ] || fail "the selections of $m still need timings after three passes"
		out=$results/drive/r1-t-$s-$pass
		mapfile -t names < <(r1py timings "$m" "$w/need" "$out" "$out.plan.json")
		step timings "$m" pass "$pass" "(${#names[@]})"
		bg bin/probe exec -cpus "$probe" -- "$bin/drive" -plan "$out.plan.json" || fail "the timings of $m failed"
		for n in "${names[@]}"; do
			cp "$out/timings/$n/times.jsonl" "$w/times/$s/$n.jsonl"
			gzip -9n "$out/timings/$n/times.jsonl"
		done
	done
	unset done_
done

step expected runs
rm -rf "$w/stub"
r1py round "$results/drive/r1" "$results/drive/r1.plan.json"
bg r1py expect "$results/drive/r1.plan.json" "$others" || fail "the in-process runs failed"
(cd "$keep" && find work -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) >"$results/work.sha256"
bin/stub -write "$w/stub"
step warm
python3 -c '
import json, sys
for c in json.load(open(sys.argv[1]))["configs"]:
    print("\n".join(c["files"]))' "$results/drive/r1.plan.json" | sort -u | while read -r f; do
	find "$f" -type f -exec cat {} + >/dev/null
done

step round
rc=0
bg bin/probe exec -cpus "$probe" -- "$bin/drive" -plan "$results/drive/r1.plan.json" || rc=$?
case $rc in
0) step done ;;
4) step "done: a response's top 10 differed from the in-process one; the round stopped" ;;
5) step "done: configurations skipped for the time left" ;;
*) fail "cmd/drive exited with $rc" ;;
esac
judged=1
exit "$rc"
