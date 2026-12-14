# Qwen4 Engram admission

Repository `Th0rgal/lean-infer`, base `657f6f4fd07f16301d46502d9fd3e8e53c6b9cda`.
Covers `LeanInfer/Models/Qwen4.lean`, `LeanInfer/Proofs/DirectIoProofs.lean` and
`LeanInfer/Host/{Runtime,HostTestCli,ServeCli}.lean`. Relies on the existing
`Host/EngramIo.lean` and `Planner/DirectIo.lean` checks.

## Required behavior

Serving, perplexity and tuning share `Qwen4Runtime.openModel`. Missing or
truncated shards used to change the computation without an error. For a
production model, select the layer-1 16-head hook from model geometry, require
a shard and check its coverage before opening any weight bank. Never substitute
zero features for a missing shard or short feature vector.

The positive path is a width-2048 model with `b.1.ple.v_proj` and a matching
`--engram` file. The loader calls `EngramShard.openPath` with
`qwen4Engram20B`. Its 160,003,584 rows need 2,666,727 complete 4096-byte
pages. The same descriptor serves subsequent reads. Each decoded page must
pass the existing header, slot, dimension and CRC checks.

## Diagnostic scope

Only the layer-1 fixture with two layers, width 64, vocabulary 64 and two
experts selects the four-head hook. Its primes 3, 5, 7 and 11 fit the first
60-row page. It still requires a shard. Models with no detected PLE layer can
omit the shard only when layer count, width and vocabulary are all below
40, 2048 and 248320 respectively. They reject a supplied shard. The server
self-check without a model remains available.

## Evidence and limits

- **Kernel-checked.** `qwen4ProductionEngram_required` proves that successful
  hook selection at width 2048 requires anchor 1 and the full hook regardless
  of layer, vocabulary or expert counts. `qwen4ProductionEngram_coverage`
  proves the planner's head-0 row-0 open check succeeds exactly for file
  sizes at least `qwen4EngramFileBytes`, including the final partial row page.
- **Executable regression checks.** `linfer-host-test` constructs a valid
  directory with a width-2048 embedding and rejects both omitted and
  miniature shards. It checks missing and misplaced anchors, the unhooked
  diagnostic policy, miniature four-head selection, and forward failure
  after detaching the fixture's shard. The miniature model still generates
  tokens and evaluates perplexity with its two-page shard.
- **Trusted and outside scope.** The host extracts dimensions and the first
  PLE value projection from the directory. Descriptor operations and
  file stability are trusted. These checks do not validate the entire
  architecture, authenticate weights, scan unread pages or establish
  numerical agreement. Keep artifact hashes and quality tests separate.
