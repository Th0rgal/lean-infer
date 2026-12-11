# lean-infer roadmap

Status against `origin/main` at `7eb4619` (PR #16). Waves 1–4 and Wave 5 parts 1–2 are merged. Wave 3 on-device skel, HVX doorbell, and host FastRPC (PRs #14–#16) are merged. WikiText-2 PPL and the full 40-layer on-device throughput gates stay open.

## Wave 1 — Done

PR #1, `a01b6bf`.

- Repo bootstrap, `BlockGraph` IR, static 8 MB VTCM + `<= 3.5 GiB` VA-bank + 4K `O_DIRECT` planner.
- `Spec.lean` (`0 sorryAx`, two-sided DMA-overlap/alignment mutants refuted).
- `LeanInferHexagon` freestanding gate, `LeanInferCpu`.

## Wave 2 — Done (parity/PPL gates deferred)

PR #2, `9d32eb4`.

- Offline `BF16+Hessian -> .linfer` v2 packer (`HQ2_HAD` + `HQ_PAGE`), HMX super-tile swizzle, rotated bit-plane codecs, `Models/Qwen4.lean`, contracts + axiom audit.

**Layer-0 parity receipts** (`Qwen/Qwen4-35B-A3B`): `all_hq8` `attn_delta=0.99982`, `moe_delta=0.99992`, `full_layer=0.99999999`.

**Still open:** WikiText-2 PPL (`< 5.25`).

## Wave 3 — Skel landed (40-layer throughput open)

- **Part 1 merged** (PR #3, `2911b4b`): whole-tree axiom audit (`LeanInferAudit`), token-level native lint, total `verify`, `LinferManifestSound`.
- **Part 2 merged** (PR #4, `07a6285`): host `O_DIRECT` shim (`c/linfer_host_shim.c`), async `EngramIo` prefetcher, closed FFI gate & `TRUSTED.md` lock on `OdirectFfi.lean`.
- **Part 3 merged** (PR #5, `7004d79`): elaboration-time code execution ban, attribute/`#`-command/import allowlists, guillemet-safe header/attribute scanning, `TRUSTED.md`-locked audit modules.
- **Part 4 merged** (PR #7, `59d104f`): persistent CDSP `rpcmem` doorbell (one command in flight, shutdown drain, split VA-bank bounds).
- **Part 5 merged** (PR #8, `13432a5`): VTCM-fused MoE schedule (`2x2 MB` user-DMA ping-pong + HVX FWHT + HMX gate/up/down + SwiGLU + weighted residual), kernel proofs, CPU differential, freestanding Hexagon lowering.
- **PR #14 merged** (`cf8f039`): Hexagon v79 unsigned-PD FastRPC skeleton (zero Hexagon SDK).
- **PR #15 merged** (`f922444`): HVX 128 B super-tile GEMV (`vrmpybusv`) and persistent rpcmem Method 2 doorbell.
- **PR #16 merged** (`7eb4619`): host `dlopen("libcdsprpc.so")` FastRPC FFI. Live SM8750 Razr Method 0 and Method 1 receipts.

**Still open:** full 40-layer on-device throughput gates (folded Razr: 0 MB page-cache growth, 0 `lmkd`/`adsp_ssr`, `>= 22 tok/s` raw decode). Sim gates still need `hexagon-sim`.

## Wave 4 — Done (on-device gate deferred)

- **Part 1 merged** (PR #9, `c49888d`): VTCM-pinned 1 MB HMX chunked WY Gated DeltaNet (30L), causal MTP tree chunk plan, kernel proofs, CPU recurrent-vs-WY differential, freestanding Hexagon lowering.
- **Part 2 merged** (PR #10, `3097905`): VTCM block-4 top-512 causal QSA FlashAttention (10L), RoPE-64 / QK-Norm / sigmoid gate, causal MTP tree mask, kernel proofs, CPU dense-vs-online-softmax differential, freestanding Hexagon lowering.

**Remaining:** the on-device `>= 350 tok/s` `pp512` prefill gate. Blocked on a full 40-layer CDSP run. Wave 2 WikiText-2 PPL stays open.

## Wave 5 — Parts 1–2 merged

- **Part 1 merged** (PR #11, `d9f7c00`): in-CDSP `M = 1..8` `blk.40` MTP speculative tree, kernel proofs, CPU speculative-vs-greedy differential.
- **Part 2 merged** (PR #12, `0718160`; daemon fix PR #13, `ff92fe2`): `linfer-serve` (`127.0.0.1:8090`, `/health`, `/v1/models`, JSON and SSE chat completions over the loopback MTP tree), a 4 KB UFS prefix cache, and an 11-run `receipts.json` campaign whose winner is the safety-passing run (0 SSR, 0 `lmkd`, 0 page-cache delta). `--cdsp` / `--cdsp-uri` publish a Method 0 receipt on `/health`.

**Remaining:** the on-device `>= 35–40+ tok/s` effective-decode gate. The loopback server does not load weights.

## Wave 6 — Blocked

Needs Waves 3–5 + Razr.

`pkgs/lean-infer.nix` + `services.lean-infer` (`127.0.0.1:8090`) in `omarchnix` / Razr NixOS SideSystem + `Th0rgal/orb` Android integration, APK build/sign/deploy, folded & unfolded airplane-mode validation, Hindsight update.

## Current External Blockers

1. **WikiText-2 PPL** — Wave 2 Layer-0 cosine receipts are in (`full_layer=0.99999999`); PPL `< 5.25` is still open.
2. **Hexagon SDK / `hexagon-sim`** — blocks differential sim gates (Waves 2–5).
3. **Full 40-layer on-device throughput** — Method 0 and Method 1 are live on the SM8750 Razr; the folded-phone and NixOS/APK gates (Waves 3–6) still need a full-model run.
