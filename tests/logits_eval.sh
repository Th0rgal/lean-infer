#!/usr/bin/env bash
# Standalone Linux test of the host scoring worker.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-logits.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
compiler=${CC:-cc}
"$compiler" -O3 -Wall -Wextra -Werror -I"${LEAN_SYSROOT:-$(lean --print-prefix)}/include" \
    -ffunction-sections -fdata-sections -Wl,--gc-sections tests/logits_eval.c \
    -pthread -lm -ldl -o "$tmp/test"
"$tmp/test"
