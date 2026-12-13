#!/usr/bin/env bash
# Runs cmd/selection -tier e2e until it has the text timings it needs (the
# PM's ruling 5 on the FiQA rehearsal). SELECTION and its arguments run
# first. Exit 0 is the selection made. Exit 3 means each encoder's winner
# lacks its timing from the query text: selection prints one line
# "need CONFIG" on stdout per missing timing, and this script runs
# TIMER CONFIG for each, one at a time, then runs SELECTION once more, which
# must exit 0. Any other status, a status 3 without a "need" line, a TIMER
# that fails, or a second status 3 stops the script with status 1.
# usage: scripts/s4-e2e.sh TIMER SELECTION [ARG...]
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: scripts/s4-e2e.sh TIMER SELECTION [ARG...]" >&2; exit 2; }
timer=$1
shift
out=$(mktemp)
trap 'rm -f "$out"' EXIT
for pass in 1 2; do
	status=0
	"$@" >"$out" || status=$?
	cat "$out"
	case $status in
	0) exit 0 ;;
	3) ;;
	*) echo "s4-e2e: selection exited with status $status" >&2; exit 1 ;;
	esac
	if [ "$pass" = 2 ]; then
		echo "s4-e2e: selection still needs text timings after they ran" >&2
		exit 1
	fi
	mapfile -t need < <(sed -n 's/^need //p' "$out")
	[ ${#need[@]} -gt 0 ] || { echo "s4-e2e: selection exited with status 3 and no need line" >&2; exit 1; }
	for c in "${need[@]}"; do
		echo "s4-e2e: timing $c from the query text"
		"$timer" "$c" || { echo "s4-e2e: $timer $c failed" >&2; exit 1; }
	done
done
