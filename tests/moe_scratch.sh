#!/usr/bin/env bash
# Linux, Lean headers and a C11 compiler. Usage: bash tests/moe_scratch.sh [--sanitize]
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=(-O3)
case "${1:-}" in
    "") ;;
    --sanitize) flags=(-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer) ;;
    *) echo "usage: bash tests/moe_scratch.sh [--sanitize]" >&2; exit 2 ;;
esac
"${CC:-cc}" "${flags[@]}" -Wall -Wextra -Werror -I"$(lean --print-prefix)/include" \
    -ffunction-sections -fdata-sections -Wl,--gc-sections tests/moe_scratch.c \
    -pthread -lm -ldl -o "$tmp/test"
"$tmp/test"
