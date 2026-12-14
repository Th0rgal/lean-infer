#!/usr/bin/env bash
# Linux ARM64 with ASIMDDP. Usage: bash tests/arm_dot.sh [--bench]
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-arm-dot.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
compiler=${CC:-cc}
"$compiler" -O3 -Wall -Wextra -Werror -I"$(lean --print-prefix)/include" \
    -ffunction-sections -fdata-sections -Wl,--gc-sections tests/arm_dot.c \
    -pthread -lm -ldl -o "$tmp/test"
"$tmp/test" "$@"
