# Optional host operation timing

**Scope.** `Th0rgal/lean-infer` from base `ef7b50f`. Files covered are
`LeanInfer/Host/OpProfile.lean`, `Runtime.lean`, `ServeCli.lean` and
`HostTestCli.lean`. See [BENCHMARKS.md](../BENCHMARKS.md) for invocation.

**Intent.** Separate expensive synchronous host calls by workload phase,
layer and operation. An aggregate cannot establish device placement or
exclusive execution time. Nested calls overlap, including every projection
inside a timed layer.

**Observable behavior.** The default runtime leaves `profile?` empty.
`Qwen4Runtime.tic` then returns zero without querying the clock and `toc`
skips aggregation. A CLI diagnostic creates one `OpProfile` for one model.
Each completed span adds one call, its processed row count, and elapsed
monotonic nanoseconds to the named bucket. The maximum is over single calls.
The end clock precedes the update. A surrounding span includes that update.
There are no per-call log writes. No labels come from user requests.

`OpTotals.add` admits at most 4096 distinct names of up to 96 bytes from the
runtime's alphanumeric, period and underscore alphabet. A full table still
accepts updates to an existing key. Counter overflow above 2⁶³−1 rejects the
entire update. Every rejected update increments `dropped` up to that limit.
Use only aggregates with zero drops. `OpProfile.writeNew` uses exclusive
creation. A write failure can leave a partial file and fails the command.

**Positive trace.** The miniature model prefills five tokens in chunks of
four and one. Generating five outputs at width one gives two calls and five
rows for `prefill.layer.0`, one row for `prefill.gemm.lm_head`, and four
calls and rows for `decode.gemm.lm_head`. The output token sequence must
match the same run with profiling disabled.

**Evidence and limits.** The host tests exercise the trace, operation names,
file collision, counter overflow and table saturation. These are executable
checks. There is no formal timing or placement theorem. Trust the host
monotonic clock and single-writer lifecycle. Sharing a collector across
concurrent generation calls is unsupported. Inference failures may leave
completed child spans without a parent. Require successful requests, a
normal CLI exit and a parseable profile before interpreting any samples.
