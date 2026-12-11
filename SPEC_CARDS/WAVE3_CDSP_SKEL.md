# Spec Card — Wave 3 (CDSP Skeleton): Hexagon v79 Unsigned-PD FastRPC & Super-Tile GEMV

- **Repo / pin:** `Th0rgal/lean-infer`, branch `feat/cdsp-v79-skel` off `origin/main` at `ff92fe2`.
- **Files:**
  - `c/linfer_cdsp_skel.c` (199 LOC, `-Wall -Wextra -Werror`, line + FNV-1a-64 locked in `TRUSTED.md`)
  - `c/hexagon_skel.lds` (25 LOC, classic 3-PHDR QuRT linker script, line + FNV-1a-64 locked in `TRUSTED.md`)
  - `TRUSTED.md`

### Spec Card: Hexagon v79 Unsigned-PD Skeleton (`c/linfer_cdsp_skel.c`, `c/hexagon_skel.lds`)

- **Intent & violation harm:** Links the Lean-emitted freestanding `hexagon-unknown-none-elf` LLVM IR (`moe.o`, `deltanet.o`, `qsa.o`) into a loadable Qualcomm Hexagon v79 (`Flags: 0x79`) FastRPC unsigned-PD shared object (`liblinfer_cdsp_skel.so`) using pure open-source LLVM 23 (`--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b`) with zero Qualcomm Hexagon SDK headers or libraries. Without the 3-PHDR `FILEHDR PHDRS` layout (`Segment#0` = `PT_LOAD` at offset `0`, no `PT_PHDR`/`PT_GNU_STACK`), QuRT's `fastrpc_shell_unsigned_3` refuses to load the skel. Without bounds validation on `pra[]` and `rows`/`cols`/`fmt`, a malformed FastRPC invocation could read out of bounds or overflow the QuRT worker thread stack.
- **Requirement mapping:**
  - `R1` (3-PHDR QuRT ELF layout: `PT_LOAD R E` at offset `0`, `PT_LOAD RW`, `PT_DYNAMIC`; zero `NEEDED` libraries; only weak HAP/QuRT imports) → `c/hexagon_skel.lds`, `c/linfer_cdsp_skel.c`
  - `R2` (Method `0`: acquires 8 MB VTCM via `HAP_request_VTCM`, queries `qurt_hvx_get_units`, invokes Lean-emitted `linfer_cdsp_moe_pingpong`, `linfer_cdsp_deltanet_chunk`, `linfer_cdsp_qsa_block4_flash`, releases VTCM, returns call-count receipt) → `linfer_cdsp_skel_handle_invoke`
  - `R3` (Method `1`: validates `fmt ≤ 3`, `0 < rows, cols ≤ 65536`, multiples of 64, and `w_len`/`x_len`/`y_len`; stages `x` in 8 MB VTCM with zero large stack arrays; runs `FWHT_64` for `HQ3_HAD`/`HQ2_HAD`; computes `HQ8`/`HQ4`/`HQ3_HAD`/`HQ2_HAD` `64×64` super-tile GEMV matching `LeanInfer.Cpu.TileRef`) → `gemv_supertiles`
- **Live SM8750 Silicon Receipts (Folded Motorola Razr 60 Ultra, `ZY22MPNPWH`, `fastrpc_shell_unsigned_3`):**
  - Method `0`: `unsigned_pd rc=0`, `open64 rc=0`, `invoke64 rc=0`, `magic=0x4c494e46`, `arch=v79`, `hvx_units=0x600` (6 × 128 B HVX), `vtcm_8mb_ok=1`, `dma_calls=9`, `hmx_calls=25`, `hvx_calls=25`, `rc_sum=0`, `0 adsp_ssr`, `0 lmkd`.
  - Method `1` on real `Qwen/Qwen4-35B-A3B` Layer-0 BF16 weights packed by `linfer-pack` vs BF16 FP64 reference:
    - `blk.0.ffn_gate_inp.weight` (`HQ8`, `256×2048`): `cos(CDSP_v79, BF16) = 0.999929` (`60.9 ms` scalar reference)
    - `blk.0.ffn_gate_shexp.weight` (`HQ4`, `512×2048`): `cos(CDSP_v79, BF16) = 0.990977`
    - `blk.0.ffn_gate_shexp.weight` (`HQ3_HAD`, `hadBlock=64`, `512×2048`): `cos(CDSP_v79, BF16) = 0.985138`
    - `blk.0.ffn_up_shexp.weight` (`HQ2_HAD`, `hadBlock=64`, `512×2048`): `cos(CDSP_v79, BF16) = 0.944241`
- **Epistemic boundary:**
  - **Proved (`kernel-checked`):** The Lean-emitted schedules (`moe.o`, `deltanet.o`, `qsa.o`) are lowered from proved contracts (`VtcmMoeProofs`, `DeltaNetProofs`, `QsaFlashProofs`, `0 sorryAx`).
  - **Unchecked (TCB):** `c/linfer_cdsp_skel.c` and `c/hexagon_skel.lds` (locked in `TRUSTED.md` by line count + FNV-1a-64 hash; compiled with `-Wall -Wextra -Werror` on LLVM 23.1.7). Current Method 1 GEMV is the scalar-correctness CDSP baseline; HVX `vlut32` + HMX 32×32 micro-kernel vectorization is the next optimization step toward the `>= 22 tok/s` raw decode and `>= 350 tok/s pp512` prefill targets.
