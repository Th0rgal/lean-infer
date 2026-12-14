#!/usr/bin/env bash
# Linux/glibc integration. Supply a CUDA-enabled linfer-host-test executable.
set -euo pipefail
cd "$(dirname "$0")/.."
exe=${1:-.lake/build/bin/linfer-host-test}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -fPIC -shared -Wl,-soname,libcuda.so.1 -DLINFER_ENABLE_CUDA -I.lake/build/cuda \
    -ffp-contract=off tests/cuda_driver.c -ldl -o "$tmp/libcuda.so.1"
mkdir "$tmp/fixture"
# Match the SONAME on the test process before dlopen. No GPU is required.
LD_PRELOAD="$tmp/libcuda.so.1" LINFER_CUDA_MIB=16 "$exe" "$tmp/fixture" > "$tmp/log" 2> "$tmp/counters" ||
    { tail -30 "$tmp/log" "$tmp/counters"; exit 1; }
grep -F '[linfer-host-test] PASS' "$tmp/log"
awk '/^\[linfer-cuda\]/ {
    print
    for (i=2; i<=NF; i++) {split($i,v,"="); total[v[1]]+=v[2]}
}
END {
    if (!total["completed"] || total["launches"] != total["completed"] ||
        !total["hits"] || !total["uploads"] || total["close_rc"]) exit 1
}' "$tmp/counters"
