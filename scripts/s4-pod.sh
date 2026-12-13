#!/usr/bin/env bash
# Runs a round of the serving stage on its pod; called by scripts/s4-start.sh
# with the pod's start time. Everything it prints also goes to
# VOL/s4/ROUND/log/pod-<pod>-<start>.log.
#
# It installs the tools (scripts/s4-setup.sh into WORK/tools, Qdrant's
# archive kept in VOL/s4/qdrant; on R0 a newer Qdrant is recorded there), then
# runs JOB, the round's command, from the repository's root, with S4_ROUND,
# S4_RESULTS (VOL/s4/ROUND/results, where the job writes everything to keep),
# S4_TOOLS and S4_DEADLINE (Unix seconds) set. The deadline leaves COPY_MIN
# (default 20) and GRACE_MIN (default 20) minutes before the pod's limit; at
# it the job gets SIGTERM, and SIGKILL a minute later.
#
# At exit, whatever the job's outcome, it copies the results out before the
# pod deletes itself: every file under S4_RESULTS but the raw records of
# cmd/load (records.tsv), which stay on the volume (the PM's ruling 4), is
# listed with its SHA-256 in VOL/s4/ROUND/keep.sha256 and packed with
# scripts/export6.py into VOL/s4/ROUND/export, with its manifest. The
# manifest and its SHA-256 are printed. With CARRY=1 the files are then
# printed by scripts/carry6.py, in self-checking chunks; with SERVE=1 they
# are served by scripts/export6.py serve on PORT (default 8000) under
# SERVE_TOKEN for the rest of the grace. It then waits out GRACE_MIN, ending
# at least a minute before the pod's limit, and exits with the job's status.
# The volume keeps the results and the packed copy until the PM deletes it.
#
# Environment: ROUND, JOB, HARD_LIMIT_MIN (or LIMIT_S, set by
# scripts/s4-start.sh); VOL (default /workspace/rl), WORK (default /root),
# COPY_MIN, GRACE_MIN, CARRY, SERVE, SERVE_TOKEN, PORT, PART_MIB (default
# 1945); QDRANT_VERSION; SKIP_SETUP=1 where the tools are installed.
set -euo pipefail
start=${1:-$(date +%s)}
repo=$(cd "$(dirname "$0")/.." && pwd)
vol=${VOL:-/workspace/rl}
work=${WORK:-/root}
round=${ROUND:?ROUND is not set}
limit_s=${LIMIT_S:-$(awk "BEGIN { printf \"%d\", ${HARD_LIMIT_MIN:?HARD_LIMIT_MIN is not set} * 60 }")}
base=$vol/s4/$round
results=$base/results
mkdir -p "$base/log" "$results"
exec > >(tee -a "$base/log/pod-${RUNPOD_POD_ID:-local}-$start.log") 2>&1
cd "$repo"
code=
jobpid=
# grace_left prints the seconds of the grace that remain, at most GRACE_MIN
# minutes and ending a minute before the pod's limit.
grace_left() {
	awk "BEGIN { w = ${GRACE_MIN:-20} * 60; l = $start + $limit_s - 60 - $(date +%s); w = (l < w ? l : w); printf \"%d\", (w > 0 ? w : 0) }"
}
finish() {
	rc=$?
	code=${code:-$rc}
	set +e
	echo "job exit $code at $(date -u +%FT%TZ); copying the results out"
	(
		cd "$base" &&
			find results -type f ! -name records.tsv -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum >keep.sha256.part &&
			mv keep.sha256.part keep.sha256
	) || echo "listing the results failed"
	echo "results to keep: $(wc -l <"$base/keep.sha256" 2>/dev/null || echo 0) files, $(cd "$base" && cut -c67- keep.sha256 2>/dev/null | tr '\n' '\0' | xargs -0 -r du -cb 2>/dev/null | tail -1 | cut -f1) bytes"
	rm -rf "$base/export"
	if [ -s "$base/keep.sha256" ]; then
		python3 scripts/export6.py pack --base "$base" --list "$base/keep.sha256" --name "s4-$round" \
			--out "$base/export" --part-bytes $((${PART_MIB:-1945} * 1048576)) &&
			python3 scripts/export6.py manifest --out "$base/export" || echo "packing failed"
	fi
	if [ -f "$base/export/manifest.tsv" ]; then
		echo "=== s4 manifest ==="
		cat "$base/export/manifest.tsv"
		echo "=== end s4 manifest ==="
		(cd "$base/export" && sha256sum manifest.tsv)
		if [ "${CARRY:-0}" = 1 ]; then
			python3 scripts/carry6.py print --out "$base/export" --chunk-kib "${CHUNK_KIB:-256}" --pause "${PAUSE:-0.6}" \
				--lead-s "${LEAD_S:-60}" --max-print-min "${MAX_PRINT_MIN:-15}" --start "$start" \
				--limit-min "$(((limit_s + 59) / 60))" --grace-min 0 || echo "carrying by the log failed"
		fi
		if [ "${SERVE:-0}" = 1 ]; then
			if printf %s "${SERVE_TOKEN:-}" | grep -qxE '[A-Za-z0-9]{16,}'; then
				python3 scripts/export6.py serve --out "$base/export" --token "$SERVE_TOKEN" --port "${PORT:-8000}" &
			else
				echo "SERVE_TOKEN must be 16 or more letters and digits; not serving"
			fi
		fi
	fi
	echo "=== s4 copy done ==="
	wait_s=$(grace_left)
	if [ "$wait_s" -gt 0 ]; then
		echo "exit $code in $wait_s s"
		sleep "$wait_s"
	fi
	exit "$code"
}
trap finish EXIT
# A signal stops the job, waits for it (timeout kills it a minute after its
# SIGTERM) and leads to the copy-out; the pod's deletion at its limit still
# holds.
trap 'echo "signal: stopping the job"; [ -n "$jobpid" ] && kill -TERM "$jobpid" 2>/dev/null && wait "$jobpid"; code=143; exit 143' TERM INT HUP
echo "pod ${RUNPOD_POD_ID:-local}, round $round, commit $(git rev-parse HEAD), started $(date -u -d "@$start" +%FT%TZ), nproc $(nproc)"
[ -n "${JOB:-}" ] || { echo "JOB is not set"; exit 1; }
tools=$work/tools
if [ "${SKIP_SETUP:-0}" != 1 ]; then
	qrec=0
	[ "$round" = R0 ] && qrec=1
	QDRANT_FROM=$vol/s4/qdrant QDRANT_RECORD=$qrec scripts/s4-setup.sh "$tools" || { echo "setup failed"; exit 1; }
	cp "$tools/tools.json" "$results/tools-${RUNPOD_POD_ID:-local}.json"
fi
export PATH=$tools/go1.27.3/go/bin:$PATH GOTOOLCHAIN=local GOFLAGS=-mod=readonly
deadline=$(awk "BEGIN { printf \"%d\", $start + $limit_s - (${COPY_MIN:-20} + ${GRACE_MIN:-20}) * 60 }")
left=$((deadline - $(date +%s)))
if [ "$left" -le 0 ]; then
	echo "no time left for the job before its deadline"
	exit 1
fi
echo "job: $JOB; deadline $(date -u -d "@$deadline" +%FT%TZ)"
set +e
S4_ROUND=$round S4_RESULTS=$results S4_TOOLS=$tools S4_DEADLINE=$deadline \
	timeout --signal=TERM --kill-after=60 "$left" bash -c "$JOB" &
jobpid=$!
wait "$jobpid"
code=$?
set -e
[ "$code" = 124 ] && echo "the job reached its deadline"
exit "$code"
