# Cumulative bank preload budget

Repository `Th0rgal/lean-infer`, sync_commit `299687d45a866500e35390cf706cd21c1ce6bd42` (base before this change).
Covered files are `LeanInfer/Contracts/BankPreload.lean`, `LeanInfer/Proofs/BankPreloadProofs.lean`, `LeanInfer/Host/Runtime.lean`, `LeanInfer/Host/ServeCli.lean` and `LeanInfer/Host/HostTestCli.lean`.

## Promise

With an explicit cap, each preloaded bank must fit the remaining cumulative payload budget and leave at least 2568 MiB in sampled headroom. Unknown headroom forces paging. A bank forced to page consumes no budget. Without a cap, the prior per-bank policy remains in effect.

`--page-expert-banks` requires a cap and excludes `--paged-moe`. It forces paging exactly when a bank has at least one member and every member is a routed projection. Membership means matching the bank ID in the validated tensor directory. The runtime recognizes exact names `b.i.moe.exp_gu` and `b.i.moe.exp_dn` for main layer indices from zero through the last detected layer, plus `mtp.l.moe.exp_gu` and `mtp.l.moe.exp_dn`. One side of a pair is enough. Cache allocation separately requires both halves paged. Shared experts, routers, lookalikes and unknown entries keep a bank eligible for ordinary capped preload, regardless of the ID or residency tag.

## Evidence

- **Proved** by `charge_covers` for rounded payload accounting and `preload_capped` for one successful decision from a supplied running total. The charge covers prior usage plus the new payload, fits the cap, and leaves 2560 MiB plus 8 MiB staging at the sample.
- **Reachable** under `preload_exact_fit`. After charging 1399 MiB, a 536 MiB bank fits a 1935 MiB cap with exactly 3104 MiB free.
- **Counterexample** in `preload_rejects_individual_fit`. An individual 536 MiB bank fits 1934 MiB, but adding it to 1399 MiB exceeds the cap. A per-bank-only comparison misses this.
- **Proved** by `expertOnlyBank_iff` and `mixed_bank_not_forced` for supplied membership and role predicates. The host checks exercise ordinary experts, an MTP-only bank at ID zero, empty and mixed banks, exact names and a width-four greedy comparison.
- **Budget example** in `expertBudget_after_dense`. With a 3072 MiB cap, 3592 MiB sampled free after preload and 1935 MiB charged, the full 1024 MiB cache request fits. Charging another 832 MiB at the same cap leaves only 305 MiB. These are upper bounds before per-bank sharing and whole-slot rounding.
- **Executable checks** exercise one byte over budget, one MiB below the headroom threshold, unavailable measurements and matching greedy tokens with a zero cap on a synthetic model.
- **Unchecked by the theorem** are CLI parsing, name resolution, the loop carrying the running total and OS readings. The cap excludes bridge buffers, model metadata, activations, KV cache, Engram reads and concurrent users. It cannot guarantee live memory, LMK, temperature, cache or throughput outcomes.
