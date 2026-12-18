#!/usr/bin/env bash
# The job of round M9 (docs/BENCHMARKS.md, Reranking served; D069), which
# scripts/s4-pod.sh runs as JOB=scripts/s4-m9.sh from the repository at COMMIT
# on a pod of 8 vCPUs without a network volume.
#
# It first writes S4_RESULTS/price.json from PRICE, as scripts/s4-r1.sh does,
# and S4_RESULTS/plan.json. Then, each step logged as "m9: <step> at <time>"
# and recorded in S4_RESULTS/steps.tsv: it builds every command into bin/
# (make build); records the machine with cmd/probe machine in machine.json;
# fetches NQ (scripts/data.sh), step 5's BM25 and BGE-base runs of NQ
# (scripts/step5-runs.sh nq) and the two rerankers with ONNX Runtime
# (scripts/rerank.sh), each checked against its committed SHA-256; fuses NQ's
# hybrid as make hybrid does and checks it against results/rerank/hybrid.sha256.
# Then it runs the four passes of cmd/rerank -time, one at a time, each
# checked against results/rerank/perquery:
#
#   minilm-all  MiniLM over the hybrid's top 100, depths 10, 20, 50 and 100,
#               every test query, one thread on each of the pod's vCPUs
#   gte-all     gte over the hybrid's top 20, likewise
#   minilm-one  MiniLM as above, the first QUERIES_ONE test queries by the
#               SHA-256 of their ID, one thread on one vCPU, the lowest whose
#               SMT sibling is also the pod's, which then stays idle; if none
#               is, the pod's lowest vCPU
#   gte-one     gte, likewise
#
# Each pass writes its summary to S4_RESULTS/<pass>.json and its records to
# <pass>.tsv when it ends; a pass stopped by the deadline writes nothing. Last,
# S4_RESULTS/m9.json gathers the figures of the passes with each pass's
# queries per second on its vCPUs and, for the passes on every vCPU, the
# dollars per 1,000 queries at cpu3g's price and at that of the cheapest type
# of price.json whose memory on those vCPUs holds the pass's peak RSS. It
# lists each pass's marks: steal over 1% of its vCPUs' time, throttling, swap
# that rose, and, for the passes on one vCPU, a sibling of that vCPU outside
# the pod, which machine.json records as one_vcpu.
#
# Exit status: 0 when every pass ran and passed its check; 3 when a pass's
# check fails, which ends the job; 1 on an error, whatever status the failed
# command had; 143 on a signal.
#
# Environment: S4_RESULTS and S4_DEADLINE (scripts/s4-pod.sh); IMAGE and
# PRICE as in scripts/s4-r1.sh; WORK (default /root), whose directory m9
# holds the inputs; PLAN_ONLY=1 to write price.json and plan.json alone. For
# a rehearsal, unset on the pod: QUERIES (default 0, every test query) and
# QUERIES_ONE (default 500), the queries of the passes on every vCPU and on
# one, and PASSES, some of the four passes in their order.
set -euo pipefail
cd "$(dirname "$0")/.."
results=${S4_RESULTS:?S4_RESULTS is not set}
: "${PRICE:?PRICE is not set}"
printf %s "${IMAGE:-}" | grep -qxE '[A-Za-z0-9._/:+-]+@sha256:[0-9a-f]{64}' ||
	{ echo "IMAGE must be the image's name and digest, NAME@sha256:HEX"; exit 1; }
for f in plan.json steps.tsv; do
	[ ! -e "$results/$f" ] || { echo "$results/$f exists: M9 has run here"; exit 1; }
done
w=${WORK:-/root}/m9
passes=${PASSES:-minilm-all gte-all minilm-one gte-one}
for p in $passes; do
	case $p in minilm-all | gte-all | minilm-one | gte-one) ;; *) echo "PASSES: $p is not a pass of M9"; exit 1 ;; esac
done
mkdir -p "$results"
# m9py COMMAND ARG...: the job's Python. "plan" checks PRICE and writes
# price.json and plan.json; "machine" writes machine.json, the record of
# cmd/probe machine with the vCPU of the passes on one and its SMT siblings,
# and prints the pod's vCPUs, their number and that vCPU; "report" writes
# m9.json.
m9py() {
	python3 - "$@" <<'EOF'
import json, os, sys

MODELS = {"minilm": ("cross-encoder/ms-marco-MiniLM-L6-v2", "10,20,50,100"),
          "gte": ("Alibaba-NLP/gte-reranker-modernbert-base", "20")}
TYPES = ("cpu3g", "cpu3c", "cpu3m")
env = os.environ


def dump(path, v):
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(v, f, indent=2)
        f.write("\n")
    os.replace(path + ".part", path)


def cpu_list(s):
    out = []
    for part in s.split(",") if s.strip() else []:
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


cmd, rest = sys.argv[1], sys.argv[2:]
if cmd == "plan":
    price_path, plan_path = rest
    try:
        p = json.loads(env["PRICE"])
        ok = bool(p["read_at"]) and all(p["types"][t][k] > 0 for t in TYPES
                                        for k in ("usd_per_vcpu_hour", "memory_gb_per_vcpu"))
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        sys.exit("PRICE needs read_at and, for cpu3g, cpu3c and cpu3m, usd_per_vcpu_hour and memory_gb_per_vcpu")
    dump(price_path, p)
    deadline = env.get("S4_DEADLINE", "")
    dump(plan_path, {
        "round": "M9", "image": env["IMAGE"], "deadline": int(deadline) if deadline else None, "work": env["w"],
        "inputs": {"nq": "scripts/data.sh", "step5": "scripts/step5-runs.sh nq",
                   "hybrid": "nq.hybrid.run, results/rerank/hybrid.sha256", "rerankers": "scripts/rerank.sh"},
        "passes": [{"name": n, "model": MODELS[n.split("-")[0]][0], "depths": MODELS[n.split("-")[0]][1],
                    "vcpus": n.split("-")[1],
                    "queries": int(env.get("QUERIES") or 0) if n.endswith("-all") else int(env.get("QUERIES_ONE") or 500)}
                   for n in env["passes"].split()],
        "check": "results/rerank/perquery",
        "rehearsal": {k: env[k] for k in ("QUERIES", "QUERIES_ONE", "PASSES") if env.get(k)},
    })
elif cmd == "machine":
    probe_path, path = rest
    m = json.load(open(probe_path))["machine"]
    cpus = sorted(m["cpus"])
    sib = {c: cpu_list(m["thread_siblings"][str(c)]) for c in cpus}
    paired = [c for c in cpus if len(sib[c]) == 2 and all(s in cpus for s in sib[c])]
    one = (paired or cpus)[0]
    dump(path, dict(m, one_vcpu={"vcpu": one, "siblings": sib[one],
                                 "siblings_outside_pod": [s for s in sib[one] if s not in cpus]}))
    print(",".join(map(str, cpus)), len(cpus), one)
elif cmd == "report":
    (out,) = rest
    price = json.load(open(os.path.join(env["results"], "price.json")))
    one = json.load(open(os.path.join(env["results"], "machine.json")))["one_vcpu"]
    report = {"price_read_at": price["read_at"], "passes": []}
    for n in env["passes"].split():
        s = json.load(open(os.path.join(env["results"], n + ".json")))
        vcpus = s["threads"]
        p = {"name": n, "model": s["model"], "queries": s["queries"], "threads": vcpus, "cpus": s["cpus"],
             "steal": s["steal"], "throttled": s["throttle_after"]["nr_throttled"] > s["throttle_before"]["nr_throttled"],
             "peak_rss_kb": s["peak_rss_kb"], "check": s["check"]["passes"], "depths": []}
        # The marks of BENCHMARKS.md, Reranking served, Passes.
        p["marks"] = [k for k, on in (("steal", s["steal"] > 0.01), ("throttling", p["throttled"]),
                                      ("swap", s["swap_used_kb"][1] > s["swap_used_kb"][0])) if on]
        if n.endswith("-one"):
            p["siblings_outside_pod"] = one["siblings_outside_pod"]
            if one["siblings_outside_pod"]:
                p["marks"].append("sibling outside the pod")
        fits = [t for t in TYPES if price["types"][t]["memory_gb_per_vcpu"] * vcpus * 2**20 >= s["peak_rss_kb"]]
        cheapest = min(fits, key=lambda t: price["types"][t]["usd_per_vcpu_hour"])
        for d in s["depths"]:
            e = {k: d[k] for k in ("k", "tokens_mean", "mean_s", "p50_s", "p99_s", "queries_per_s")}
            if n.endswith("-all"):
                # A query holds one vCPU for its time: 1,000 queries cost
                # 1,000 times the mean time in vCPU-hours.
                for t in ("cpu3g", cheapest):
                    e["usd_per_1000_" + t] = 1000 * d["mean_s"] / 3600 * price["types"][t]["usd_per_vcpu_hour"]
            p["depths"].append(e)
        report["passes"].append(p)
    dump(out, report)
else:
    sys.exit(f"m9py: {cmd}?")
EOF
}
export w results passes IMAGE PRICE QUERIES="${QUERIES:-}" QUERIES_ONE="${QUERIES_ONE:-}" PASSES="${PASSES:-}"
m9py plan "$results/price.json" "$results/plan.json"
[ "${PLAN_ONLY:-0}" != 1 ] || exit 0

# tree PID: PID and every process under it.
tree() {
	local c
	echo "$1"
	for c in $(grep -l "^PPid:[[:space:]]*$1\$" /proc/[0-9]*/status 2>/dev/null | cut -d/ -f3); do tree "$c"; done
}
# step NAME: ends the step that runs, in steps.tsv, and begins NAME.
cur=
began=
step() {
	local now
	now=$(date -u +%FT%TZ)
	[ -z "$cur" ] || printf '%s\t%s\t%s\t0\n' "$cur" "$began" "$now" >>"$results/steps.tsv"
	cur=$* began=$now
	echo "m9: $* at $now"
}
fail() {
	echo "m9: $* at $(date -u +%FT%TZ)"
	exit 1
}
# bg COMMAND...: runs COMMAND in the background and waits for it, so that a
# signal reaches the trap at once.
bg() {
	"$@" &
	wait "$!"
}
# At exit, SIGTERM to every process under the job. Only a verdict ends the
# job with 0 or 3, and a signal with 143; any other status becomes 1.
judged=
stop_all() {
	local rc=$? p
	if [ -z "$judged" ] && [ "$rc" != 1 ] && [ "$rc" != 143 ]; then
		echo "m9: a command failed with status $rc at $(date -u +%FT%TZ)"
		rc=1
	fi
	[ -z "$cur" ] || printf '%s\t%s\t%s\t%s\n' "$cur" "$began" "$(date -u +%FT%TZ)" "$rc" >>"$results/steps.tsv"
	p=$(tree $$ | tail -n +2)
	[ -z "$p" ] || kill -TERM $p 2>/dev/null || true
	exit "$rc"
}
trap stop_all EXIT
trap 'echo "m9: stopped by a signal at $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

step make build
bg make build
step machine
mkdir -p "$w"
bin/probe machine >"$w/probe-machine.json"
read -r all nall one < <(m9py machine "$w/probe-machine.json" "$results/machine.json") || fail "the machine cannot be read"
echo "m9: passes on every vCPU on $all, on one vCPU on $one"

step inputs
bg scripts/data.sh "$w" nq
bg scripts/step5-runs.sh "$w/step5" nq
bg bin/fuse -bm25 "$w/step5/runs/bm25/nq.run" -bge "$w/step5/runs/BAAI_bge-base-en-v1.5/nq.run" -rrf "$w/nq.hybrid.run" -norm /dev/null
grep ' nq.hybrid.run$' results/rerank/hybrid.sha256 | (cd "$w" && sha256sum -c -)
bg scripts/rerank.sh "$w/rerank"

for p in $passes; do
	step pass "$p"
	case $p in minilm-*) model=cross-encoder/ms-marco-MiniLM-L6-v2 depths=10,20,50,100 ;; *) model=Alibaba-NLP/gte-reranker-modernbert-base depths=20 ;; esac
	case $p in *-all) cpus=$all threads=$nall n=${QUERIES:-0} ;; *) cpus=$one threads=1 n=${QUERIES_ONE:-500} ;; esac
	rc=0
	bg bin/probe exec -cpus "$cpus" -- bin/rerank -time "$results/$p.tsv" -queries "$n" -threads "$threads" \
		-model "$model" -assets "$w/rerank" -ort "$w/rerank/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1" \
		-data "$w/nq" -sums results/rerank/hybrid.sha256 -first "$w/nq.hybrid.run@$depths" -check results/rerank/perquery \
		>"$results/$p.json.part" || rc=$?
	case $rc in
	0) mv "$results/$p.json.part" "$results/$p.json" ;;
	3)
		mv "$results/$p.json.part" "$results/$p.json"
		echo "m9: $p: the timed queries are not those of results/rerank/perquery at $(date -u +%FT%TZ)"
		judged=1
		exit 3
		;;
	*) fail "cmd/rerank of $p exited with $rc" ;;
	esac
done
step report
m9py report "$results/m9.json"
step done
judged=1
exit 0
