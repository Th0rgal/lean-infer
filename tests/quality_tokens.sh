#!/usr/bin/env bash
# Tokenizer imports only Init. Keep the .olean and fixtures in a private directory.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/LeanInfer/Host"
lean -j1 -M 1024 -o "$tmp/LeanInfer/Host/Tokenizer.olean" LeanInfer/Host/Tokenizer.lean
export LEAN_PATH="$tmp"
printf 'YQ== 0\nYg== 1\nYWI= 2\nIA== 3\n' > "$tmp/tokenizer"
printf 'ab a' > "$tmp/text"
lean -j1 -M 1024 --run scripts/quality_tokens.lean "$tmp/tokenizer" "$tmp/text" 2 "$tmp/tokens"
printf '\002\000\000\000\003\000\000\000' | cmp - "$tmp/tokens"
