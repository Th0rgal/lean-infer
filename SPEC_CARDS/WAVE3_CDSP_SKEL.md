# Spec Card — Wave 3 (CDSP Skeleton): Hexagon v79 Unsigned-PD FastRPC, HVX GEMV & Doorbell

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/cdsp-hvx-vec` off `origin/main` at `cf8f039`.
- **Files:**
   - `c/linfer_cdsp_skel.c` (298 LOC, `-Wall -Wextra -Werror`, line + FNV-1a-64 locked in `TRUSTED.md`)
  - `c/hexagon_skel.lds` (25 LOC, classic 3-PHDR QuRT linker script, line + FNV-1a-64 locked in `TRUSTED.md`)
  - `TRUSTED.md`

### Spec Card: Hexagon v79 Unsigned-PD Skeleton (`c/linfer_cdsp_skel.c`, `c/hexagon_skel.lds`)

- **Intent & violation harm:** Links the Lean-emitted freestanding `hexagon-unknown-none-elf` LLVM IR (`moe.o`, `deltanet.o`, `qsa.o`) into a loadable Qualcomm Hexagon v79 (`Flags: 0x79`) FastRPC unsigned-PD shared object (`liblinfer_cdsp_skel.so`) using pure open-source LLVM 23 (`--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b`) with zero Qualcomm Hexagon SDK headers or libraries. Without the 3-PHDR `FILEHDR PHDRS` layout QuRT's `fastrpc_shell_unsigned_3` refuses to load the skel. Without bounds validation on `pra[]`, `rows`/`cols`/`fmt`, and Method 2 arena offsets, a malformed invocation could read out of bounds.
- **Requirement mapping:**
  - `R1` (3-PHDR QuRT ELF layout: `PT_LOAD R E` at offset `0`, `PT_LOAD RW`, `PT_DYNAMIC`; zero `NEEDED` libraries; only weak HAP/QuRT imports) → `c/hexagon_skel.lds`, `c/linfer_cdsp_skel.c`
  - `R2` (Method `0`: acquires 8 MB VTCM via `HAP_request_VTCM`, queries `qurt_hvx_get_units`, invokes Lean-emitted `linfer_cdsp_moe_pingpong`, `linfer_cdsp_deltanet_chunk`, `linfer_cdsp_qsa_block4_flash`, releases VTCM, returns call-count receipt) → `linfer_cdsp_skel_handle_invoke`
   - `R3` (Method `1`: validates `fmt ≤ 3`, `0 < rows, cols ≤ 65536`, multiples of 64, and `w_len`/`x_len`/`y_len`; stages `x` in 8 MB VTCM; runs `FWHT_64` for `HQ3_HAD`/`HQ2_HAD`; quantizes each column tile once into a 128 B zero-padded `xb` in VTCM only when `((uintptr_t)vtcm & 127) == 0`, or in `.bss` when `col_tiles ≤ 64`, else returns `-4`; non-finite activations quantize as `0` and a non-finite `amax` is clamped; executes HVX only when `qurt_hvx_lock` and `qurt_hvx_unlock` both resolve and `qurt_hvx_lock(1)` (`QURT_HVX_MODE_128B`) returns `0`, otherwise returns `-10` and never issues `vrmpy`. Nibble and bit-plane codes are the 128 B `idx` vector itself, passed to `vrmpybusv` with no `vlut` rewrite. `V6_extractw_128B` is summed at byte offsets `0, 4, …, 60`) → `gemv_supertiles`
  - `R4` (Method `2`: one shared 64 B `DoorbellState` (56 B payload + `pad[2]`) plus one uncached `rpcmem` arena (`RPCMEM_FLAG_UNCACHED`); acquires 8 MB VTCM once for the loop and releases it on every exit; initializes `seen` from the current `seq` so a stale value cannot fire on re-entry; polls `seq` with `dmpause` until `cmd == 0xFFFFFFFF` or the idle-spin cap; reads `fmt`/`rows`/`cols`/`had_block`/`w_off`/`x_off`/`y_off` once; `cmd == 1` dispatches `gemv_supertiles`, any other `cmd` returns `-11`; every offset and length checked in `uint64_t` with 4 B alignment; `done_seq` is stored with `__ATOMIC_RELEASE` on the shutdown, unknown-cmd, bad-offset, and success paths) → `doorbell_loop`
- **HVX numerical check:** `LeanInfer.Cpu.testHvxGemvCosine` (`linfer-cpu-test`) models the same int8 `vrmpy` group dot. Measured cosine against the scalar FP32 group dot: `HQ4 0.999978`, `HQ8 0.999995`, `HQ3_HAD 0.999990`, `HQ2_HAD 0.999994` (gate `>= 0.9999`).
- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** The Lean-emitted schedules (`moe.o`, `deltanet.o`, `qsa.o`) are lowered from proved contracts (`0 sorryAx`).
  - **Unchecked (TCB):** `c/linfer_cdsp_skel.c` and `c/hexagon_skel.lds` (locked in `TRUSTED.md` by line count + FNV-1a-64 hash; compiled with `-Wall -Wextra -Werror` on LLVM 23). The HVX path quantizes activations to int8, so it matches the scalar FP32 GEMV only up to the cosine gate above, not bit-exactly.
