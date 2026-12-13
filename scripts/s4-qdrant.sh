#!/usr/bin/env bash
# Starts Qdrant as the serving rounds run it (D027, D060), in the foreground,
# so that its PID is this script's: pinned with taskset to CPUS, the server's
# vCPUs of BENCHMARKS.md, Machine; its thread pools at THREADS (default 8):
# searches, the API's workers, the optimizer's CPU budget and its threads;
# listening on 127.0.0.1 only; storage and snapshots under DIR, on the pod's
# own disk; telemetry to Qdrant's servers off; idle keep-alive connections
# kept for 3600 s, against Qdrant's default of 5, so that cmd/load's pool of
# 512 stays open between requests as it does against cmd/serve (D048, D061).
# Every other setting is Qdrant's default. The process's Cpus_allowed_list
# can be read back from /proc/<pid>/status after each run.
# Environment: QDRANT, the binary (default
# WORK/tools/qdrant-QDRANT_VERSION/qdrant, WORK default /root and
# QDRANT_VERSION default 1.20.3, as scripts/s4-setup.sh installs it), THREADS.
# usage: scripts/s4-qdrant.sh CPUS DIR [PORT]
set -euo pipefail
cpus=${1:?usage: scripts/s4-qdrant.sh CPUS DIR [PORT]}
dir=${2:?usage: scripts/s4-qdrant.sh CPUS DIR [PORT]}
port=${3:-6333}
threads=${THREADS:-8}
bin=${QDRANT:-${WORK:-/root}/tools/qdrant-${QDRANT_VERSION:-1.20.3}/qdrant}
mkdir -p "$dir/storage" "$dir/snapshots"
export QDRANT__STORAGE__STORAGE_PATH=$dir/storage
export QDRANT__STORAGE__SNAPSHOTS_PATH=$dir/snapshots
export QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS=$threads
export QDRANT__STORAGE__PERFORMANCE__OPTIMIZER_CPU_BUDGET=$threads
export QDRANT__STORAGE__OPTIMIZERS__MAX_OPTIMIZATION_THREADS=$threads
export QDRANT__SERVICE__MAX_WORKERS=$threads
export QDRANT__SERVICE__HOST=127.0.0.1
export QDRANT__SERVICE__HTTP_PORT=$port
export QDRANT__SERVICE__GRPC_PORT=$((port + 1))
export QDRANT__SERVICE__HTTP_KEEP_ALIVE_TIMEOUT_SEC=3600
export QDRANT__TELEMETRY_DISABLED=true
cd "$dir"
exec taskset -c "$cpus" "$bin"
