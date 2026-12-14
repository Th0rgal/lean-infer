#!/usr/bin/env bash
# Portable kernel replay. Requires a C11 compiler, libm and timeout.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=(-O2)
case "${1:-}" in
    "") ;;
    --sanitize) flags=(-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer) ;;
    *) echo "usage: bash tests/cdsp_replay.sh [--sanitize]" >&2; exit 2 ;;
esac
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror "${flags[@]}" tests/cdsp_replay.c -lm -o "$tmp/replay"
timeout 30 "$tmp/replay"
