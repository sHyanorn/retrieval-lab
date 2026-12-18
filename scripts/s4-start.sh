# The container start command of a pod of the serving rounds (R0, G1, R1,
# R2a, R2b, R2c, M9), passed verbatim to bash -c. Before anything else it sets
# the two deletions made inside the pod: when this shell exits, whatever the
# outcome (a signal included), and at HARD_LIMIT_MIN minutes from its start.
# Then it records the pod in VOL/s4/pods, fetches the repository at COMMIT
# onto the pod's own disk and runs scripts/s4-pod.sh, which gives the round's
# job a deadline that leaves time to copy its results out before the limit.
# The third deletion is the operator's, from outside: the pod's name ends in its
# deadline (rl-s4-<round>-until-<YYYYMMDDTHHMMZ>) and scripts/s4-expired.py
# lists the pods past it.
# DEADLINE, the time in the pod's name (scripts/s4-expired.py name), ends
# the pod's limit earlier when the container started late, so that the name
# never gives a time before the pod deletes itself.
# Environment: COMMIT, HARD_LIMIT_MIN, ROUND, DEADLINE and those of
# scripts/s4-pod.sh;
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
# A signal stops the round's script and waits for its copy-out; the deletion
# at the limit still holds.
trap 'echo "signal: stopping"; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null && wait "$child"; exit 143' TERM INT HUP
[ -n "${HARD_LIMIT_MIN:-}" ] || { echo "HARD_LIMIT_MIN is not set"; exit 1; }
printf %s "$HARD_LIMIT_MIN" | grep -qxE '[0-9]+(\.[0-9]+)?' || { echo "HARD_LIMIT_MIN must be a number of minutes"; exit 1; }
limit_s=$(awk "BEGIN { printf \"%d\", $HARD_LIMIT_MIN * 60 }") || exit 1
if [ -n "${DEADLINE:-}" ]; then
	printf %s "$DEADLINE" | grep -qxE '[0-9]{8}T[0-9]{4}Z' || { echo "DEADLINE must be YYYYMMDDTHHMMZ"; exit 1; }
	end=$(date -u -d "$(printf %s "$DEADLINE" | sed -E 's/^([0-9]{4})([0-9]{2})([0-9]{2})T([0-9]{2})([0-9]{2})Z$/\1-\2-\3T\4:\5:00Z/')" +%s) ||
		{ echo "DEADLINE must be YYYYMMDDTHHMMZ"; exit 1; }
	[ $((end - start)) -lt "$limit_s" ] && limit_s=$((end - start))
	[ "$limit_s" -gt 0 ] || { echo "DEADLINE has passed"; exit 1; }
fi
(sleep "$limit_s" && echo "time limit: deleting the pod" && del) &
vol=${VOL:-/workspace/rl}
work=${WORK:-/root}
case "${ROUND:-}" in R0 | G1 | R1 | R2a | R2b | R2c | M9) ;; *) echo "ROUND must be R0, G1, R1, R2a, R2b, R2c or M9"; exit 1 ;; esac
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
