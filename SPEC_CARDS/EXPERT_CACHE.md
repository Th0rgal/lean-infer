# Paged expert pair cache

Base `ca20c89d743f9b5c0262dbdf4885dbab535344e0`. Applies to the bank
preload contract and proofs, host runtime, O_DIRECT FFI, server CLI and
`c/linfer_host_shim.c`.

## Allocation

Caching is off by default. To request up to 2 GiB for paged experts within
a 4 GiB combined weight budget, add
`--expert-cache-mib 2048 --preload-limit-mib 4096`. A positive request
requires an explicit preload limit. Whole banks are charged first. Cache
capacity comes from the remaining budget and sampled memory above 2568 MiB.
Unknown headroom, no eligible bank or a share too small to hold a pair leaves
that portion uncached. Failed mappings abort model initialization and unwind
the opened banks. Reopening a model starts with empty caches.

The planner shares the resulting bytes equally across distinct paged
gate/up banks with a paged down projection. The first pair in layer order
sets the sizes per bank. Each mapping includes metadata, slot padding and
rounding to the OS page size. Its size bounds resident cache bytes even
when pages are populated lazily. The process also needs worker scratch,
activations, KV state, bridge buffers and other memory outside this cap.

Before generation and perplexity requests, low or unknown sampled headroom
releases cache mappings until the next load. This is a request-boundary
check. It cannot prevent pressure within a request. Callers must serialize
configuration with inference. A busy reconfiguration fails.

## Reads and lifetime

Each slot holds the immutable bytes of both projections. The gate/up bank
owns the mapping. A key includes both offsets and the down bank identity
and generation. The cache uses up to eight ways per set with least-recently
used replacement. When one routed layer call activates more than half of a
bank's total cache slots (`num_active * 2 > pairs`), existing hits and empty
cold slots are still used, while misses against occupied sets bypass
eviction to private scratch so wide prefill sweeps do not churn hot decode
entries. A worker holds a slot exclusively through both projections.
Busy collisions and incompatible sizes use ordinary scratch. The bank lock
protects lookup and publication. Failed fills invalidate their slots.
Closing a bank waits for active operations, frees its mapping and invalidates
dependent entries before reuse. Model files must remain immutable while open.

`bankCacheGet` reports per-bank counters. Logs at close or before trimming
use the same fields. A released mapping returns zero.

| Tag | Field | Meaning |
| --- | --- | --- |
| 0 | pairs | Allocated slots |
| 1 | hits | Reused pairs |
| 2 | misses | Admitted fills, including unsuccessful reads |
| 3 | evictions | Admitted fills replacing occupied slots |
| 4 | bypasses | Accesses using ordinary scratch while configured |
| 5 | logical_bytes_saved | Hit count times the two payload lengths |
| 6 | reserved_bytes | Total mapped bytes including overhead |

Logical bytes exclude alignment and filesystem amplification. Use process
I/O counters to measure actual storage traffic. The strace route extractor
requires caching disabled because hits issue no reads.

## Evidence

`expertBudget_bounded` proves that a positive grant requires an explicit cap
and a memory sample, fits the request and remaining cap, leaves the sampled
reserve, and converts safely to UInt64 bytes. `expertBudget_share` bounds
equal shares, and `expertBudget_nonvacuous` checks two admissions and a
missing sample. The native cache, ABI and sampling remain trusted.

Run `linfer-host-test` for repeated greedy output and budget checks.
Run `bash tests/expert_cache.sh` on Linux for paired reads, warm hits,
eviction, busy slots, read failures, bank lifetime and output parity.
These fixtures do not establish full-model locality or hardware performance.
