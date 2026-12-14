#!/usr/bin/env bash
# Local, read-only diagnostics. Output is PRIVATE pending manual review.
set -euo pipefail
umask 077
if [[ $# -ne 1 ]]; then
  echo 'Usage: collect_inventory.sh NEW_OUTPUT_DIRECTORY' >&2
  exit 2
fi
out=$1
mkdir -m 700 -- "$out"
status="$out/status.tsv"
printf 'check\texit_status\n' > "$status"
capture() {
  local name=$1; shift
  local rc=0
  if ! command -v "$1" >/dev/null 2>&1; then
    printf '%s\t%s\n' "$name" 'unavailable' >> "$status"
    return 0
  fi
  timeout 30s "$@" > "$out/$name.txt" 2>&1 || rc=$?
  printf '%s\t%s\n' "$name" "$rc" >> "$status"
}
capture gpu nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
capture gpu_topology nvidia-smi topo -m
capture cpu lscpu
capture numa numactl --hardware
capture pci lspci
capture rdma rdma link
capture storage lsblk -o NAME,TYPE,SIZE,ROTA
capture kernel uname -sr
capture cuda nvcc --version
# No collection of environment variables, tokens or hostnames.
printf 'Private inventory captured at %s; manually review before any export.\n' "$out"
