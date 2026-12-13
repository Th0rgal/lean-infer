# Cumulative bank preload budget

Repository `Th0rgal/lean-infer`, sync_commit `7ff756ed72b0788fbdba0c1bf02309bdbe13c480` (base before this change).
Covered files are `LeanInfer/Contracts/BankPreload.lean`, `LeanInfer/Proofs/BankPreloadProofs.lean`, `LeanInfer/Host/Runtime.lean`, `LeanInfer/Host/ServeCli.lean` and `LeanInfer/Host/HostTestCli.lean`.

## Promise

With an explicit cap, each preloaded bank must fit the remaining cumulative payload budget and leave at least 2568 MiB in sampled headroom. Unknown headroom forces paging. A bank forced to page consumes no budget. Without a cap, the prior per-bank policy remains in effect.

## Evidence

- **Proved** by `charge_covers` for rounded payload accounting and `preload_capped` for one successful decision from a supplied running total. The charge covers prior usage plus the new payload, fits the cap, and leaves 2560 MiB plus 8 MiB staging at the sample.
- **Reachable** under `preload_exact_fit`. After charging 1399 MiB, a 536 MiB bank fits a 1935 MiB cap with exactly 3104 MiB free.
- **Counterexample** in `preload_rejects_individual_fit`. An individual 536 MiB bank fits 1934 MiB, but adding it to 1399 MiB exceeds the cap. A per-bank-only comparison misses this.
- **Executable checks** exercise one byte over budget, one MiB below the headroom threshold, unavailable measurements and matching greedy tokens with a zero cap on a synthetic model.
- **Unchecked by the theorem** are CLI parsing, the loop carrying the running total and OS readings. The cap excludes bridge buffers, model metadata, activations, KV cache, Engram reads and concurrent users. It cannot guarantee live memory, LMK, temperature, cache or throughput outcomes.
