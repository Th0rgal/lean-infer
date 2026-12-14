# Off-device llama.cpp references

Use [scripts/llama_reference.py](scripts/llama_reference.py) to pin the
comparison engine independently of the checkpoint. Each build gets a fresh
directory and a machine-readable `reference.json`. The command does not
download weights, start a model server or access a phone.

## Source provenance

| Variant | ggml-org/llama.cpp revision | Expected Git tree |
| --- | --- | --- |
| `upstream` | [0980447](https://github.com/ggml-org/llama.cpp/commit/0980447e53de96698b19db261baba9a21d6a3707) | `e01ab11346ead8dcbe3a14174f43588cdd7940b7` |
| `tri-base` | [dd3417b](https://github.com/ggml-org/llama.cpp/commit/dd3417bdc5072487e8d3b2e2e631de29eefd3c23) | `7f2050bafabcb81f85ba11dcfe888d70ccdcace6` |
| `tri-v2` | `dd3417b` plus the published patch | `725efa6efb0f36586a7cc7a8c23a3ef17e68705c` |

The [published instructions](https://huggingface.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF/blob/8f8d506e318960bc6c18515d2494a270a2755af7/README.md)
name master without an exact commit. The [patch](https://huggingface.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF/raw/8f8d506e318960bc6c18515d2494a270a2755af7/patches/tri-v2.patch)
has SHA-256 `9fd9bd68041826daf14dd844d36121a46cbc92020771635e58dae56b62db8c98`.
Its preimages for `ggml-backend.cpp`, `llama-mmap.cpp` and `qwen4exp.cpp`
match `dd3417b` (`88def15`, `5f158b6`, `215b78a`). This reconstructs a
compatible baseline. The exact historical Android binary remains unverified.
The patch fails to apply to `0980447` at the scheduler. Compare `tri-v2`
against `tri-base` to isolate the patch from upstream changes.

The [upstream converter](https://github.com/ggml-org/llama.cpp/blob/0980447e53de96698b19db261baba9a21d6a3707/conversion/qwen4exp.py)
registers `Qwen4MoeForConditionalGeneration` under `qwen4exp`. The
[graph](https://github.com/ggml-org/llama.cpp/blob/0980447e53de96698b19db261baba9a21d6a3707/src/models/qwen4exp.cpp)
includes hyper-connections, PLE n-gram lookup, gated DeltaNet, QSA, routed
experts and a single MTP block. Configuration and GGUF tensors determine
which paths run. Verify the 40-layer trunk, block 40, Engram table, tokenizer,
backend placement and actual speculative counters before accepting a run.
The two published Full40 GGUF variants have different expert formats. Each
uses shard 2 for the Engram table. Neither variant establishes quality parity
with a particular `.linfer` file by name alone.

## Reproduce the builds

Use a Linux checkout with Python 3.10+, Git, curl, a C/C++ toolchain, CMake
3.24+ and Ninja. Native CPU detection makes binaries host-specific. Run each
case on the intended benchmark host. The script uses one compile job.

```sh
python3 scripts/llama_reference.py upstream build/up-smoke
python3 scripts/llama_reference.py tri-base build/base-smoke
python3 scripts/llama_reference.py tri-v2 build/patch-smoke
python3 scripts/llama_reference.py upstream build/up-cpu --stage tools
python3 scripts/llama_reference.py upstream build/up-cuda --stage tools --cuda
```

- `--stage source` fetches the pinned commit, checks the patch digest if used,
  verifies the exact Git tree and probes the source for model support.
- The default `objects` stage additionally compiles the Qwen4 model translation
  unit, scheduler and mmap code. It exercises all three files touched by
  the patch. It performs no link or inference test.
- `--stage tools` builds `llama-server`, `llama-perplexity` and `llama-bench`,
  runs their help commands and records binary hashes. Use `--cuda` only with
  a compatible CUDA toolkit and an available, assigned GPU. This targets
  the architecture detected on that host. Hexagon, Vulkan and Metal stay off.
  Even with tri-v2 enabled these runs cannot establish Qualcomm throughput.
- For offline reuse pass `--local-repo /path/to/llama.cpp` containing the
  requested commit and its full tree, plus `--patch /path/to/tri-v2.patch`
  for tri-v2. Local fetches use Git protocol v2 to support non-tip commits.
  The receipt records the input paths in `local_repo` and `local_patch`.
  Downloads use `upstream` and `patch_url` respectively.
  A changed patch must fail before application. Use a new output directory
  for every invocation. Keep the receipt, build logs, `cmake/CMakeCache.txt`
  and `cmake/compile_commands.json`. Check the **stage** and `complete` flag.

Run `python3 -B tests/llama_reference_test.py` for offline regression checks
using a temporary Git clone and synthetic CMake data. No compiler is needed.

## Run controlled comparisons

First verify the executable against a completed tools receipt. This example
uses the CPU build and runs the historical 8 × 512 WikiText-2 protocol.

```sh
set -eu
REF=build/up-cpu
python3 - "$REF" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
r = json.loads((root / "reference.json").read_text())
if not r["complete"] or r["stage"] != "tools":
    raise SystemExit("incomplete tool build")
for tool in ("llama-server", "llama-bench", "llama-perplexity"):
    digest = hashlib.sha256((root / "cmake/bin" / tool).read_bytes()).hexdigest()
    if digest != r["binary_sha256"][tool]:
        raise SystemExit("binary mismatch: " + tool)
print(r["variant"], r["revision"], r["tree"])
PY
"$REF/cmake/bin/llama-perplexity" -m "$SHARD1" -f "$WIKITEXT" \
    -c 512 -b 512 -ub 512 --chunks 8 -t 4 -ngl 0 --no-warmup
```

Supply the first GGUF path in `SHARD1` with its matching shard 2 in the same
directory. Set `WIKITEXT` to the exact detokenized test file. Both pins have
the same [perplexity implementation](https://github.com/ggml-org/llama.cpp/blob/0980447e53de96698b19db261baba9a21d6a3707/tools/perplexity/perplexity.cpp)
with SHA-256 `393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24`.
Check that all eight windows ran, with 255 predictions each. The tool can
add BOS based on tokenizer metadata. Match the actual token IDs at each
window boundary and the scored targets before comparing perplexities.

For chat latency, use the controlled `scripts/bench.py` harness when present.
Set `engine` to `llama.cpp`, `binary` to the verified server, `revision` to
the full base commit, and `build_flags` to the recorded configuration.
Preserve the variant, patch SHA-256 and final tree in the manifest and
retain the build receipt beside the chat receipt. List **both** GGUF paths
under `artifacts` with the first named `model`. Supply the same independent
tokenization and quality evidence, CPU IDs, residency and context limits as
the Lean run. A CPU width-1 example uses the following arguments.

```json
{"args":["-ngl","0","--no-warmup","--no-cache-prompt","--cache-ram","0"]}
```

For GPU residency change the offload settings explicitly and verify placement
and memory pressure in server logs. For width 4 add
`"mtp_args":["--spec-type","draft-mtp","--spec-draft-n-max","3"]`. The anchor
accounts for one token of Lean width. Verify actual draft counts and
acceptances in the reference logs. Both pins define predicted time after
prompt completion, with the first sampled token coming from prompt logits.
The comparison uses identical output lengths and entire request time.

```sh
python3 scripts/bench.py run llama-case.json llama-run.json
python3 scripts/bench.py compare llama-run.json lean-run.json
```

The patch reorders shared-expert graph construction. Its optional runtime
switches are `LLAMA_MMAP_RANDOM`, `LLAMA_SCHED_ASYNC_OVERLAP` and
`LLAMA_SCHED_PROFILE`. Record explicit values beside each receipt and vary
one switch at a time. Leave profiling disabled during timed comparisons.
Logical overlap, hardware execution, memory usage and speedups each require
separate measurements.
