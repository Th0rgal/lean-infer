# CPU phase comparison with shared Qwen4 prompt IDs

**Scope.** `Th0rgal/lean-infer` from `f7f20fd385e6aa5c6b2ad397f76a2eea7dc5acc9`.
Covers `scripts/bench.py`, `scripts/bench_cpu.py`, `scripts/bench_tokens.lean`
and `tests/bench_http.py`, `tests/bench_cpu_test.py`, `tests/bench_tokens.py`.

**Purpose.** Two chat templates can produce different IDs for messages with
the same length. This diagnostic shares one rendered input across the Lean
chat path and llama.cpp's integer-array completion path. It requires width 1
and records separate host-facing phase rates. A phase receipt is incompatible
with the ordinary chat request speedup command.

## Input and length checks

- `bench.chat_body` creates the exact single-user request with thinking off.
  `bench_tokens.lean` applies `parseChatMessagesJson` and `encodeChatMessages`
  with generation enabled and reasoning effort `off`, matching the loaded
  model branch of `LeanInfer/Host/Serve.lean`. It includes the reasoning-effort
  system message and ends with the two empty thinking markers. The runner
  requires first ID 248045 and last IDs 248068 and 248069. It rechecks the
  body hash before each engine and submits the actual ID list to llama.cpp.
- At upstream `0980447e53de96698b19db261baba9a21d6a3707` and tri base
  `dd3417bdc5072487e8d3b2e2e631de29eefd3c23`, see
  `tools/server/server-context.cpp` (`post_completions_oai`,
  `handle_completions_impl`) and `tools/server/server-common.cpp`
  (`tokenize_input_prompts`, `tokenize_input_subprompt`). An array of numbers
  reaches `json_prompt.get<llama_tokens>()` as one sequence. No string
  tokenization or BOS insertion occurs there. The tri patch leaves this path
  unchanged. This is a source-derived property of the specified revisions.
- For every request including warmups, require both usage prompt lengths
  equal to the exact array length, llama.cpp `prompt_n` equal to it and
  `cache_n=0`. An additional BOS without a corresponding deletion would
  increase this length and fail. Both engines must report exactly `tg+1`
  completions. Require a length stop and corresponding `predicted_n` on
  llama.cpp. Both phase durations must be positive.

## Evidence boundary

The synthetic 128-ID loopback fixture checks the entire submitted array and
both response shapes. An extra evaluated token, a cache hit, absent cache
evidence, wrong reference tree, changed binary and mismatched source IDs are
rejection cases. The separate Lean smoke fixture uses a byte vocabulary and
checks the complete expected sequence including non-ASCII input, quotes,
newline and literal control-looking text. The initial system marker must be
the first ID. See [BENCHMARKS.md](../BENCHMARKS.md) for commands.

These checks do not prove an executable implements its recorded source.
Trust the build, tokenizer module, immutable files, toolchain and operator
provenance. Length evidence cannot detect same-length substitutions, an
incompatible vocabulary or checkpoint conversion errors. There is no
kernel proof of server behavior, device placement or numerical parity here.
Whole-request ratios, quality verdicts and performance claims are outside
scope.
