#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-cuda-moe.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
prefix=$(lean --print-prefix)
flags=(-DLINFER_ENABLE_CUDA -I.lake/build/cuda -ffp-contract=off -Wall -Wextra -Werror -O2)
echo 'int linfer_test_driver = 1;' > "$tmp/marker.c"
cc "${flags[@]}" -fPIC -shared -Wl,-soname,libcuda.so.1 tests/cuda_driver.c "$tmp/marker.c" -ldl -o "$tmp/libcuda.so.1"
cc "${flags[@]}" -I"$prefix/include" tests/cuda_moe.c -pthread -lm -ldl \
    -L"$prefix/lib/lean" -Wl,-rpath,"$prefix/lib/lean" -lleanshared -o "$tmp/test"
LD_PRELOAD="$PWD/$tmp/libcuda.so.1" LINFER_CUDA_MIB=16 "$tmp/test" "$tmp/weights"
