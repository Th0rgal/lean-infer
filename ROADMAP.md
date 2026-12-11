# lean-infer roadmap

Status against `origin/main` at `d9f7c00` (Wave 5 part 1). Waves 1–2 are done. Wave 3 parts 1–5 are merged. Wave 4 parts 1–2 are merged. Wave 5 part 1 (in-CDSP `blk.40` MTP tree) is on `feat/w5-mtp-tree`. Wave 5 part 2 (`linfer serve` and 11-run auto-tuning) is in review on `feat/w5-serve-and-tune`. The on-device remainder stays blocked on weights, the Hexagon simulator, and Razr hardware. Wave 2 parity/PPL and the Wave 3–5 Razr gates stay open.

## Wave 1 — Done

PR #1, `a01b6bf`.

- Repo bootstrap, `BlockGraph` IR, static 8 MB VTCM + `<= 3.5 GiB` VA-bank + 4K `O_DIRECT` planner.
- `Spec.lean` (`0 sorryAx`, two-sided DMA-overlap/alignment mutants refuted).
- `LeanInferHexagon` freestanding gate, `LeanInferCpu`.

## Wave 2 — Done (parity/PPL gates deferred)

PR #2, `9d32eb4`.

- Offline `BF16+Hessian -> .linfer` v2 packer (`HQ2_HAD` + `HQ_PAGE`), HMX super-tile swizzle, rotated bit-plane codecs, `Models/Qwen4.lean`, contracts + axiom audit.

**Deferred:** 1-layer `hexagon-sim` vs `LeanInferCpu` vs BF16 cosine similarity (`>= 0.9995`) and WikiText-2 PPL (`< 5.25`) — blocked on Qwen4 weights location and `hexagon-sim`.

## Wave 3 — In Progress

- **Part 1 merged** (PR #3, `2911b4b`): whole-tree axiom audit (`LeanInferAudit`), token-level native lint, total `verify`, `LinferManifestSound`.
- **Part 2 merged** (PR #4, `07a6285`): host `O_DIRECT` shim (`c/linfer_host_shim.c`), async `EngramIo` prefetcher, closed FFI gate & `TRUSTED.md` lock on `OdirectFfi.lean`.
- **Part 3 merged** (PR #5, `7004d79`): elaboration-time code execution ban, attribute/`#`-command/import allowlists, guillemet-safe header/attribute scanning, `TRUSTED.md`-locked audit modules.
- **Part 4 merged** (PR #7, `59d104f`): persistent CDSP `rpcmem` doorbell (one command in flight, shutdown drain, split VA-bank bounds).
- **Part 5 merged** (PR #8, `13432a5`): VTCM-fused MoE schedule (`2x2 MB` user-DMA ping-pong + HVX FWHT + HMX gate/up/down + SwiGLU + weighted residual), kernel proofs, CPU differential, freestanding Hexagon lowering.

**Remaining:** on-device folded Razr gate (0 MB page-cache growth, 0 `lmkd`/`adsp_ssr`, `>= 22 tok/s` raw decode). On-device/sim gates blocked on Motorola Razr 60 Ultra (`SM8750`), Hexagon SDK (`hexagon-sim`), and Qwen4 weights.

## Wave 4 — Done (on-device gate deferred)

- **Part 1 merged** (PR #9, `c49888d`): VTCM-pinned 1 MB HMX chunked WY Gated DeltaNet (30L), causal MTP tree chunk plan, kernel proofs, CPU recurrent-vs-WY differential, freestanding Hexagon lowering.
- **Part 2 merged** (PR #10, `3097905`): VTCM block-4 top-512 causal QSA FlashAttention (10L), RoPE-64 / QK-Norm / sigmoid gate, causal MTP tree mask, kernel proofs, CPU dense-vs-online-softmax differential, freestanding Hexagon lowering.

**Remaining:** the on-device `>= 350 tok/s` `pp512` prefill gate. Blocked on Razr, the Hexagon simulator, and Qwen4 weights. Wave 2 parity/PPL stays open on the same blockers.

## Wave 5 — Part 2 in review

- **Part 1** (`feat/w5-mtp-tree`, `d9f7c00`): in-CDSP `M = 1..8` `blk.40` MTP speculative tree, kernel proofs, CPU speculative-vs-greedy differential.
- **Part 2 in review** (`feat/w5-serve-and-tune`): `linfer-serve` (`127.0.0.1:8090`, `/health`, `/v1/models`, JSON and SSE chat completions over the loopback MTP tree), a 4 KB UFS prefix cache, and an 11-run `receipts.json` campaign whose winner is the safety-passing run (0 SSR, 0 `lmkd`, 0 page-cache delta).

**Remaining:** the on-device `>= 35–40+ tok/s` effective-decode gate. Blocked on Razr, the Hexagon simulator, and Qwen4 weights. The loopback server does not load weights.

## Wave 6 — Blocked

Needs Waves 3–5 + Razr.

`pkgs/lean-infer.nix` + `services.lean-infer` (`127.0.0.1:8090`) in `omarchnix` / Razr NixOS SideSystem + `Th0rgal/orb` Android integration, APK build/sign/deploy, folded & unfolded airplane-mode validation, Hindsight update.

## Current External Blockers

1. **Qwen4 weights location** — blocks Wave 2 parity/PPL and every later on-device or sim gate that needs the model.
2. **Hexagon SDK / `hexagon-sim`** — blocks differential sim gates (Waves 2–5).
3. **Motorola Razr 60 Ultra (`SM8750`) hardware access** — blocks on-device CDSP, folded-phone, and NixOS/APK gates (Waves 3–6).
