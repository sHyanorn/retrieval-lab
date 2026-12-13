#!/usr/bin/env bash
# Runs cmd/selection until it has the timings it needs (selection asks for
# the winners' timings one at a time). SELECTION and its arguments run first. Exit 0 is the
# selection made. Exit 3 means timings are missing: selection prints one line
# "need CONFIG vector" or "need CONFIG text" on stdout per missing timing,
# and this script runs TIMER CONFIG KIND for each, one at a time, KIND being
# vector or text (the timer writes <times>/CONFIG.jsonl or
# <times>/CONFIG.text.jsonl on half A), then runs SELECTION again. It runs
# SELECTION at most 3 times. Any other status, a status 3 without a valid
# "need" line, a TIMER that fails, or a status 3 on the third run stops the
# script with status 1.
# usage: scripts/s4-e2e.sh TIMER SELECTION [ARG...]
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: scripts/s4-e2e.sh TIMER SELECTION [ARG...]" >&2; exit 2; }
timer=$1
shift
out=$(mktemp)
trap 'rm -f "$out"' EXIT
for pass in 1 2 3; do
	status=0
	"$@" >"$out" || status=$?
	cat "$out"
	case $status in
	0) exit 0 ;;
	3) ;;
	*) echo "s4-e2e: selection exited with status $status" >&2; exit 1 ;;
	esac
	if [ "$pass" = 3 ]; then
		echo "s4-e2e: selection still needs timings after 3 runs" >&2
		exit 1
	fi
	mapfile -t need < <(grep '^need ' "$out" || true)
	[ ${#need[@]} -gt 0 ] || { echo "s4-e2e: selection exited with status 3 and no need line" >&2; exit 1; }
	for line in "${need[@]}"; do
		read -r word config kind extra <<<"$line"
		if [ -z "$config" ] || [ -n "$extra" ] || { [ "$kind" != vector ] && [ "$kind" != text ]; }; then
			echo "s4-e2e: cannot read \"$line\"" >&2
			exit 1
		fi
		echo "s4-e2e: timing $config ($kind)"
		"$timer" "$config" "$kind" || { echo "s4-e2e: $timer $config $kind failed" >&2; exit 1; }
	done
done
