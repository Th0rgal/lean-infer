# Output projection during prefill and rollback

Repository `Th0rgal/lean-infer`, sync_commit `1a65905ef64d963747a9102c9cc26907d75dd43c` (base).
Covered files are `LeanInfer/Host/Runtime.lean` and `LeanInfer/Host/HostTestCli.lean`.

## Required behavior

Every input position must advance the entire backbone, including Engram history, recurrent state, attention caches and the last hidden streams. Only the final prompt position provides logits for the first generated token. Its projection belongs to prefill time. A zero-output call still consumes its prompt.

`forwardBackbone` returns the hidden streams and updated cache. `projectLogits` takes the streams but no cache. The existing `forwardBatch` interface still projects every row or just the final row, and still accepts empty input. PPL warmup and MTP rollback consume hidden state only. PPL scoring and speculative verification need all requested logits.

## Checks and boundaries

- A five-token prompt split after token four must produce the same greedy output as whole-prompt or single-token prefill. The host test also checks zero requested outputs.
- Two 64-token PPL windows compare chunk sizes 8 and 32. Skipping warmup state would change the scored predictions.
- The existing sparse attention test compares speculative and greedy generation across an indexer boundary.
- These are executable regressions. They do not prove numerical equivalence for every model, DSP performance or device safety. No safety or model-selection threshold changes.
