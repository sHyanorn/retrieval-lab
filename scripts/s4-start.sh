# The container start command of a pod of the serving rounds (R0, G1, R1,
# R2a, R2b, R2c), passed verbatim to bash -c. Before anything else it sets
# the two deletions made inside the pod: when this shell exits, whatever the
# outcome (a signal included), and at HARD_LIMIT_MIN minutes from its start.
# Then it records the pod in VOL/s4/pods, fetches the repository at COMMIT
# onto the pod's own disk and runs scripts/s4-pod.sh, which gives the round's
# job a deadline that leaves time to copy its results out before the limit.
# The third deletion is the PM's, from outside: the pod's name ends in its
# deadline (rl-s4-<round>-until-<YYYYMMDDTHHMMZ>) and scripts/s4-expired.py
# lists the pods past it.
# Environment: COMMIT, HARD_LIMIT_MIN, ROUND and those of scripts/s4-pod.sh;
# VOL (default /workspace/rl), WORK (default /root) and REPO_URL. Runpod sets
# RUNPOD_POD_ID and RUNPOD_API_KEY, the pod's own key. Without HARD_LIMIT_MIN
# the pod deletes itself at once. With DRY_RUN=1 the deletion is printed.
set -u
start=$(date +%s)
del() {
	if [ "${DRY_RUN:-0}" = 1 ]; then
		echo "dry run: curl -fsS -X DELETE -H 'Authorization: Bearer \$RUNPOD_API_KEY' https://api.runpod.io/v2/pods/${RUNPOD_POD_ID:-}"
		return
	fi
	for i in 1 2 3; do
		curl -fsS -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" && return
		sleep 20
	done
	runpodctl pod delete "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID"
}
trap 'echo "exit: deleting the pod"; del' EXIT
child=
trap 'echo "signal: stopping"; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null; exit 143' TERM INT HUP
[ -n "${HARD_LIMIT_MIN:-}" ] || { echo "HARD_LIMIT_MIN is not set"; exit 1; }
limit_s=$(awk "BEGIN { printf \"%d\", $HARD_LIMIT_MIN * 60 }") || exit 1
(sleep "$limit_s" && echo "time limit: deleting the pod" && del) &
vol=${VOL:-/workspace/rl}
work=${WORK:-/root}
case "${ROUND:-}" in R0 | G1 | R1 | R2a | R2b | R2c) ;; *) echo "ROUND must be R0, G1, R1, R2a, R2b or R2c"; exit 1 ;; esac
mkdir -p "$vol/s4/pods" &&
	printf '{"pod": "%s", "round": "%s", "commit": "%s", "start": "%s", "hard_limit_min": %s, "deadline": "%s"}\n' \
		"${RUNPOD_POD_ID:-local}" "$ROUND" "${COMMIT:-}" "$(date -u -d "@$start" +%FT%TZ)" "$HARD_LIMIT_MIN" \
		"$(date -u -d "@$((start + limit_s))" +%FT%TZ)" >"$vol/s4/pods/${RUNPOD_POD_ID:-local}-$start.json" || exit 1
echo "pod ${RUNPOD_POD_ID:-local}, round $ROUND, started $(date -u -d "@$start" +%FT%TZ), deleting itself by $(date -u -d "@$((start + limit_s))" +%FT%TZ)"
rm -rf "$work/rl"
git clone -q "${REPO_URL:-https://github.com/sHyanorn/retrieval-lab}" "$work/rl" &&
	git -C "$work/rl" checkout -q "$COMMIT" &&
	{
		LIMIT_S=$limit_s "$work/rl/scripts/s4-pod.sh" "$start" &
		child=$!
		wait "$child"
	}
