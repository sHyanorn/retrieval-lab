#!/usr/bin/env bash
# Installs into DIR the tools of the serving rounds that scripts/s4-tools.sha256
# pins: Go 1.27.3, Temurin JDK 21.0.13.1+2, Anserini 2.3.0's fat jar (Lucene
# 10.5.0), uv 0.11.32, and Qdrant's static x86_64 Linux release (musl)
# QDRANT_VERSION (default 1.20.3), since its glibc build needs glibc 2.43; then the faiss harness's Python environment from
# comparators/faiss/uv.lock (uv sync --frozen). Every download is checked
# against its SHA-256 before it is unpacked; an archive counts as unpacked once
# its .ok file exists. Qdrant's archive is taken from QDRANT_FROM, a directory
# that holds it (the network volume), when it is there, and downloaded
# otherwise; once checked, it is copied there if missing. A Qdrant version
# without a line in scripts/s4-tools.sha256 is installed only with
# QDRANT_RECORD=1 (R0, QDRANT_VERSION set to the latest 1.x tag): its SHA-256
# is computed, printed and written to DIR/qdrant.sha256, and, with
# QDRANT_FROM, that line is copied there too. It writes DIR/tools.json: each tool's version, the
# SHA-256 of its download, and the Python and packages uv installed.
# Environment: QDRANT_VERSION, QDRANT_FROM, QDRANT_RECORD, SKIP_GO=1 where Go
# 1.27.3 is already installed, OFFLINE=1 to fail instead of downloading.
# usage: scripts/s4-setup.sh DIR
set -euo pipefail
dir=${1:?usage: scripts/s4-setup.sh DIR}
repo=$(cd "$(dirname "$0")/.." && pwd)
sums=$repo/scripts/s4-tools.sha256
qv=${QDRANT_VERSION:-1.20.3}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
cd "$dir"
get() {
	[ -f "$2" ] && return
	[ "${OFFLINE:-0}" = 1 ] && { echo "missing $2 and OFFLINE=1" >&2; return 1; }
	curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 --max-time 1800 -o "$2.part" "$1" && mv "$2.part" "$2"
}
# check NAME [SUMS]: the file NAME against its line in SUMS (default the
# repository's list); a missing line is an error.
check() {
	local line
	line=$(grep -E "^[0-9a-f]{64}  $1\$" "${2:-$sums}") || { echo "no SHA-256 for $1" >&2; return 1; }
	echo "$line" | sha256sum -c --quiet - || { echo "SHA-256 of $1 differs" >&2; return 1; }
}
sum() { grep -E "  $1\$" "${2:-$sums}" | cut -c1-64; }
unpack() { # unpack ARCHIVE DEST
	[ -f "$2.ok" ] && return
	rm -rf "$2" && mkdir -p "$2" && tar -C "$2" -xzf "$1" --no-same-owner && touch "$2.ok"
}

if [ "${SKIP_GO:-0}" != 1 ]; then
	get https://go.dev/dl/go1.27.3.linux-amd64.tar.gz go1.27.3.linux-amd64.tar.gz
	check go1.27.3.linux-amd64.tar.gz
	unpack go1.27.3.linux-amd64.tar.gz go1.27.3
fi

jdk=OpenJDK21U-jdk_x64_linux_hotspot_21.0.13.1_2.tar.gz
get "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/$jdk" $jdk
check $jdk
unpack $jdk jdk-21.0.13.1
java=$(echo "$dir"/jdk-21.0.13.1/*/bin/java)
[ -x "$java" ] || { echo "no java in $dir/jdk-21.0.13.1" >&2; exit 1; }

jar=anserini-2.3.0-fatjar.jar
get "https://repo1.maven.org/maven2/io/anserini/anserini/2.3.0/$jar" $jar
check $jar

uvt=uv-x86_64-unknown-linux-gnu.tar.gz
get "https://github.com/astral-sh/uv/releases/download/0.11.32/$uvt" $uvt
check $uvt
unpack $uvt uv-0.11.32
uv=$dir/uv-0.11.32/uv-x86_64-unknown-linux-gnu/uv

qt=qdrant-$qv-x86_64-unknown-linux-musl.tar.gz
qsums=$sums
if [ -n "${QDRANT_FROM:-}" ] && [ -f "$QDRANT_FROM/$qt" ] && [ ! -f "$qt" ]; then
	cp "$QDRANT_FROM/$qt" "$qt.part" && mv "$qt.part" "$qt"
fi
get "https://github.com/qdrant/qdrant/releases/download/v$qv/qdrant-x86_64-unknown-linux-musl.tar.gz" "$qt"
if ! grep -qE "  $qt\$" "$sums"; then
	if [ -n "${QDRANT_FROM:-}" ] && [ -f "$QDRANT_FROM/qdrant.sha256" ] && grep -qE "  $qt\$" "$QDRANT_FROM/qdrant.sha256"; then
		qsums=$QDRANT_FROM/qdrant.sha256
	elif [ "${QDRANT_RECORD:-0}" = 1 ]; then
		sha256sum "$qt" >qdrant.sha256
		echo "recorded: $(cat qdrant.sha256)"
		qsums=$dir/qdrant.sha256
		if [ -n "${QDRANT_FROM:-}" ]; then
			mkdir -p "$QDRANT_FROM"
			cp "$qt" "$QDRANT_FROM/$qt.part" && mv "$QDRANT_FROM/$qt.part" "$QDRANT_FROM/$qt"
			cp qdrant.sha256 "$QDRANT_FROM/qdrant.sha256"
		fi
	else
		echo "Qdrant $qv has no SHA-256 in $sums; set QDRANT_RECORD=1 to record it (R0)" >&2
		exit 1
	fi
fi
check "$qt" "$qsums"
# The volume keeps the archive checked here, so that later pods take it from
# there (D027).
if [ -n "${QDRANT_FROM:-}" ] && [ ! -f "$QDRANT_FROM/$qt" ]; then
	mkdir -p "$QDRANT_FROM"
	cp "$qt" "$QDRANT_FROM/$qt.part" && mv "$QDRANT_FROM/$qt.part" "$QDRANT_FROM/$qt"
fi
unpack "$qt" qdrant-$qv
[ -x qdrant-$qv/qdrant ] || { echo "no qdrant binary in $dir/qdrant-$qv" >&2; exit 1; }

export UV_CACHE_DIR=$dir/uv-cache UV_PYTHON_INSTALL_DIR=$dir/uv-python
export UV_PROJECT_ENVIRONMENT=$dir/faiss-env
"$uv" sync --frozen --project "$repo/comparators/faiss" --no-dev
py=$dir/faiss-env/bin/python

{
	printf '{\n'
	[ "${SKIP_GO:-0}" != 1 ] && printf '  "go": {"version": "1.27.3", "sha256": "%s"},\n' "$(sum go1.27.3.linux-amd64.tar.gz)"
	printf '  "jdk": {"version": "%s", "sha256": "%s"},\n' "$("$java" -version 2>&1 | grep -m1 -i version | sed 's/"/\\"/g')" "$(sum $jdk)"
	printf '  "anserini": {"version": "2.3.0", "lucene": "10.5.0", "sha256": "%s"},\n' "$(sum $jar)"
	printf '  "uv": {"version": "0.11.32", "sha256": "%s"},\n' "$(sum $uvt)"
	printf '  "qdrant": {"version": "%s", "sha256": "%s"},\n' "$qv" "$(sum "$qt" "$qsums")"
	printf '  "python": "%s",\n' "$("$py" -c 'import platform; print(platform.python_version())')"
	printf '  "packages": %s\n' "$("$py" -c 'import json, importlib.metadata as m; print(json.dumps({d.metadata["Name"]: d.version for d in m.distributions()}, sort_keys=True))')"
	printf '}\n'
} >tools.json.part
mv tools.json.part tools.json
cat tools.json
