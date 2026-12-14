# Expert cache replay

Use `scripts/replay_experts.py` to estimate how much routed expert traffic a cache could avoid during **scalar decode**. The simulator uses only the Python 3 standard library. Results are hypotheses for an off-device experiment. They are insufficient to qualify mobile performance, memory headroom or thermals.

## Input and reproduction

Supply CSV with the header `token,layer,expert`. Optional extra named columns are ignored. Record one dispatch per row in actual dispatch order, before cache filtering. Start token and layer indices at zero. Each token visits every layer in order. Within a layer list each selected expert once, preserving its actual order. Expert IDs are local to a layer. Defaults are 40 layers, 256 experts per layer and top 8. The reader rejects missing groups, duplicate experts, out-of-range IDs and partial tokens. The format does not represent batched prefill, speculative trees or rollbacks.

For captured traces, keep the prompt, workload boundaries, tokenizer, model and executable hashes, capture commands and build revision alongside the CSV. Use one trace per workload for cold runs. To model mixed workloads with a shared cache, concatenate the scalar traces with continuously renumbered tokens. Capture does not require prompt text in the CSV.

```sh
python3 scripts/replay_experts.py routes.csv --origin captured \
  --bits 3 --base-mib 1935 --workspace-mib 512 \
  --bandwidth-mb-s 2000 --latency-us 100 --queue-depth 8 > replay.json
python3 -B tests/replay_experts_test.py
```

A synthetic example shows why the layer ID matters.

```sh
printf 'token,layer,expert\n0,0,1\n0,1,1\n' > toy.csv
python3 scripts/replay_experts.py toy.csv --origin synthetic \
  --layers 2 --top-k 1 --available-mib 5017 5018
```

Both layers choose expert 1. One slot thrashes on the second pass under LRU. Two slots serve both requests from memory on that pass. The JSON includes SHA-256 digests of the script and CSV. The origin label is supplied by the caller.

## What is modeled

* **Payload.** A cache entry contains one gate/up and one down projection of the same expert. A 64 × 64 packed tile carries 128 bytes of scales. Qwen4 uses hidden size 2048 and intermediate size 512. The simulator charges 512 tiles for gate/up and 256 for down. At three bits, a miss reads 851,968 + 425,984 bytes. The two spans are assumed page-aligned. Without caching, 40 × 8 misses cost 408,944,640 bytes per token. Use `--bits 2` or `--bits 4` to estimate a different uniform layout holding the routes fixed. Re-record routes for quality-changing conversions.
* **Memory.** Start with 4 through 10 GiB available in a 16 GiB system. Subtract the [bank headroom and staging reserve](../SPEC_CARDS/BANK_PRELOAD.md) of 2,568 MiB, the non-expert bank charge and a workspace allowance, then divide by the entry size and round down. The default 512 MiB workspace is an assumption. Budget measured peak activations, KV, metadata, DMA and in-flight reads here. If fixed charges cannot fit, the scenario reports `fits_fixed_costs=false`. A separate run with `--base-mib 536` can model the smaller resident bank, but omits the added dense reads.
* **Policies.** LRU evicts the least recently used entry. Segmented LRU promotes repeat hits into a protected segment capped at 80% of slots, demotes its oldest overflow, and evicts the oldest unprotected entry. Each policy starts empty and then replays the same trace once without resetting. The repeat is a warm reuse experiment, which may overstate cross-prompt locality. The histogram at index i counts layer visits with i misses.
* **Lower bound.** For an empty equal-size cache, `cold_min_misses` retains the entries whose next requests are closest, including the option to serve a request without caching it. Replacing a retained later use by an earlier one cannot postpone a hit past the later use, so this offline policy minimizes misses for this order. The bound assumes indivisible pairs, fixed routes, no initial prefetch and no compression. It is not a prediction for an online policy. The tests compare it against exhaustive cache-state enumeration over every six-request trace on three keys with zero to three slots.
* **Queue.** Each missed pair admits two separate reads in gate/up then down order. Queue depth limits outstanding requests. Each request pays a fixed latency that can overlap other requests, followed by a transfer on one shared bus in submission order. A slot is reused upon transfer completion. The queue drains at each layer boundary. Throughput uses decimal MB/s, with transfer durations rounded up to nanoseconds. Defaults are hypothetical. Vary all three queue controls against measured storage profiles.

Expert-only I/O excludes embeddings, dense weights, Engram, extra alignment reads, controller read amplification, cache lookup costs and compute. No overlap with computation or prefetch across layers is assumed. The simulated elapsed time cannot be converted into end-to-end tokens per second. Compare the total measured reads per token separately before claiming any overall reduction.

## Linux capture from the paged host

At revision `ba1b134`, the paged host issues a gate/up read and then a down read on the same thread for each active expert. A scalar step visits eight different experts per layer. Capture only the test process and write its trace to private storage. The log reveals file paths and access patterns. Keep it separate from timing measurements because tracing changes scheduling and latency.

Use an otherwise idle local endpoint. The following example assumes a verified, unmodified `.linfer` model, Engram shard and tokenizer, with absolute paths in shell variables. Start this one-request process in one terminal.

```sh
umask 077
strace -f -qq -s 0 -yy -e trace=pread64 -e signal=none -o reads.log \
  linfer-serve --host 127.0.0.1 --port 18137 --max-requests 1 \
    --model "$MODEL" --engram "$ENGRAM" --tokenizer "$TOKENIZER" \
    --mtp-width 1 --prefix-entries 0 --preload-limit-mib 0
```

Once ready, issue one non-streaming request from a second terminal. Do not query health on this instance because that would consume the one request.

```sh
umask 077
curl -fsS -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-linfer","messages":[{"role":"user","content":"Count from one to twenty."}],"max_tokens":16,"stream":false,"enable_thinking":false}' \
  http://127.0.0.1:18137/v1/chat/completions > response.json
```

After successful server exit, run the converter. It prints the required replay bit width on stderr. This example assumes three bits.

```sh
python3 -B scripts/replay_strace.py "$MODEL" reads.log response.json --mtp-width 1 > routes.csv
python3 -B scripts/replay_experts.py routes.csv --origin captured --bits 3 > replay.json
python3 -B tests/replay_strace_test.py
```

The converter checks header and directory CRCs, file ranges and supported expert geometry. It reads no weight payload, so verify the model hash independently. For a relocated model, pass the original absolute filename with `--model-path`. Match the command flags above. The converter needs the exact Linux strace format, including TIDs, decoded file paths and successful full reads. It pairs split calls and records the observed order of gate/up syscall **entries**. Thread scheduling can change that order even if the selected sets match. The replay's queue model is independent of observed timing.

The token embedding and **all** routed experts must be paged. A small preload cap works only if it leaves those tensors paged. The converter requires 40 Qwen4 blocks, 256 experts per block, a common HQ2/HQ3/HQ4 format and page-aligned expert spans. It checks embedding read counts against the 64-token prefill chunks and scalar steps, discards prefill groups and validates the 40 ordered layers and paired reads in every step. A decode step that predicts a stop token still did work and is included. Each output row represents one selected expert, with zero-based token indices starting at the first decode step.

The converter rejects incomplete groups, mismatched counts, accepted speculative tokens and malformed reads. The width flag is an operator declaration. Syscalls alone cannot prove the server settings, detect every missing prefill expert, or distinguish all altered traces. Do not use this converter on batched servers, multiple requests, PPL runs, MTP widths above one, cached experts or changed read layouts. The Linux fixture exercises real strace on sparse synthetic weights, without requiring the original model.
