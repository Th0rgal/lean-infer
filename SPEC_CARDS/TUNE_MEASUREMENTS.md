# Raw measurements for live tuning

Repository `Th0rgal/lean-infer`, sync_commit `c887f29290e70ddd667f579efda2ed10cb680d6f` (base).
Covered files are `LeanInfer/Contracts/TuneReceipts.lean`, `LeanInfer/Proofs/TuneReceiptsProofs.lean`, `LeanInfer/Host/Runtime.lean` and `LeanInfer/Host/HostTestCli.lean`.

## What the receipt records

Every live run, including a rejected one, carries a `measurements` object. A receipt constructed without measurements retains the original JSON shape. The existing whole-token score still drives selection.

- Compute prefill tokens per second as `1000 * promptTokens / prefillMs`.
- Compute decode tokens per second as `1000 * decodedTokens / decodeMs`. The first output comes from prefill. A zero elapsed time gives no measurable rate.
- `mtpSteps` and `mtpAccepted` are generation counters. Acceptance can precede truncation at the output limit.
- Subtract `cachedBeforeKiB` from `cachedAfterKiB` using signed arithmetic for the global cache change. The safety field `pageCacheDeltaKb` still reports only growth. System activity can affect both endpoints.

## Evidence and limits

`tuneMeasurements_independent` states that changing only the optional measurements preserves the safety predicate and pairwise ranking. The theorem covers the Lean definitions. It does not certify clock accuracy, counter collection or JSON serialization.

A regression uses 15 decoded tokens in 57,765 ms. Rounding the result up would admit a run with a zero whole-token score. Dropping the raw fields would hide its 0.25967 tok/s rate and a cache decrease of 4 KiB. Host tests check both cases, the legacy JSON shape and all eleven live samples on a miniature model.
