#!/usr/bin/env bash
# Linux, Lean shared runtime, and a filesystem supporting O_DIRECT.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d ./build-expert-dsp.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
compiler=${CC:-cc}
prefix=$(lean --print-prefix)
flags=(-O2)
case "${1:-}" in
    "") ;;
    --sanitize) flags=(-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer) ;;
    *) echo "usage: bash tests/expert_dsp.sh [--sanitize]" >&2; exit 2 ;;
esac
"$compiler" "${flags[@]}" -Wall -Wextra -Werror -I"$prefix/include" \
    tests/expert_dsp.c c/linfer_cdsp_skel.c -pthread -lm -ldl \
    -L"$prefix/lib/lean" -Wl,-rpath,"$prefix/lib/lean" -lleanshared -o "$tmp/test"
timeout 60 "$tmp/test" "$tmp/weights"
