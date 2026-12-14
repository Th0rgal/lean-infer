#!/usr/bin/env bash
# Linux, on a filesystem that supports O_DIRECT. Usage: bash tests/expert_cache.sh
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-expert-cache.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
compiler=${CC:-cc}
"$compiler" -O3 -Wall -Wextra -Werror -I"$(lean --print-prefix)/include" \
    -ffunction-sections -fdata-sections -Wl,--gc-sections tests/expert_cache.c \
    -pthread -lm -ldl -o "$tmp/test"
timeout 60 "$tmp/test" "$tmp/weights"
