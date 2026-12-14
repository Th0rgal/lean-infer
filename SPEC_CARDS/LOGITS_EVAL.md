# Host logits and perplexity

The host scorer consumes finite FP32 rows with at least two vocabulary
entries. Greedy selection returns the smallest ID attaining the row
maximum. In scoring mode each row must have exactly one in-range UInt32
target. Every mode rejects the whole batch on a nonfinite logit, including
a non-target NaN or negative infinity.

For row maximum `m` and target ID `t`, the double-precision loss is

```text
(m - x[t]) + log(sum(exp(x[i] - m)))
```

The sum contains a term equal to one, and every term is at most one.
Subtracting the target before adding the logarithm preserves the loss for
large common offsets. Two tied logits always contribute log(2), even at
the largest finite FP32 value.

Each worker writes only its own rows. Invalid rows receive `UINT32_MAX`
for argmax or `-1` for loss. The vocabulary cap of one million and
nonnegative losses keep those values outside the valid range. After the
join the caller checks all results, releases scratch on error and raises
an IO error through the existing FFI. At most 4,096 finite FP32 rows are
summed in FP64.

Mode 0 returns argmax IDs. Mode 1 returns the eight-byte FP64 sum as before.
Mode 2 returns the same sum and then all validated FP64 row losses in order.
The host selects mode 2 only for scored chunks with `--ppl-trace`. It appends
the target bytes submitted to the scorer to `scored_ids.u32` and the loss
suffix to `nll.f64`. It still accumulates the first eight bytes exactly once
per chunk. The maximum extra FFI payload is 32 KiB.

The host checks token bounds before UInt32 conversion, including warmup
IDs. It requires a finite perplexity of at least one before publishing
the trace completion marker. Partial traces may remain after an error.

## Checks and boundaries

Run `bash tests/logits_eval.sh` on Linux for worker arithmetic and shard
boundaries. Run `linfer-host-test` for FFI error propagation, early token
validation and trace publication. [Offline replay](../docs/QUALITY.md)
independently checks the recorded logits, target IDs and native losses.
Two exchanged losses can preserve the sum while corrupting both rows.
`tests/quality_test.py` checks this case and deterministic tie ranks.
These executable checks do
not establish model quality or prove the upstream projections correct.
