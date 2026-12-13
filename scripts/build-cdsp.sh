#!/usr/bin/env bash
# From the repository root, after building linfer-hexagon-emit.
set -euo pipefail
out=${1:-.lake/build/cdsp}
mkdir -p "$out"
cc=${CLANG:-clang}
ld=${LLD:-ld.lld}
dsp=(--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -O3 -fPIC -ffreestanding)
for graph in moe deltanet qsa; do
    .lake/build/bin/linfer-hexagon-emit "$graph" > "$out/$graph.ll"
    "$cc" "${dsp[@]}" -c "$out/$graph.ll" -o "$out/$graph.o"
done
"$cc" "${dsp[@]}" -Wall -Wextra -Werror -c c/linfer_cdsp_skel.c -o "$out/skel.o"
"$ld" -shared -T c/hexagon_skel.lds -soname liblinfer_cdsp_skel.so \
    "$out"/{skel,moe,deltanet,qsa}.o -o "$out/liblinfer_cdsp_skel.so"

# Only SONAMEs and dynamic symbol definitions reach the link. Never install stubs.
android=(--target=aarch64-linux-android -ffreestanding -fPIC -fno-stack-protector)
stub() {
    local lib=$1 sym
    shift
    for sym; do
        printf '.global %s\n.type %s, %%function\n%s: brk #0\n' "$sym" "$sym" "$sym"
    done | "$cc" "${android[0]}" -x assembler -c - -o "$out/$lib.o"
    "$ld" -shared -soname "$lib.so" "$out/$lib.o" -o "$out/$lib.so"
}
stub libc __libc_init recv sendmsg
stub libdl dlopen dlsym
"$cc" "${android[@]}" -Wall -Wextra -Werror -O2 -c c/linfer_cdsp_bionic.c -o "$out/bionic.o"
"$ld" -pie -z relro -z now -z noexecstack -z max-page-size=16384 --no-undefined \
    --dynamic-linker /system/bin/linker64 "$out"/{bionic.o,libc.so,libdl.so} -o "$out/linfer-cdsp-bionic"
