# Replay the paged expert cache on LP64

Use this offline simulator to separate set conflicts and stranded bank capacity from the cost of the selected routes. It follows the cache policy in `linfer_host_shim.c`, `Runtime.lean` and `BankPreload.lean` at `0e0aba5183f3bd571cc65511085f91d33b4ea402`. Results describe **serial access to immutable weights**. Timing, CPU utilization, storage amplification and thermal behavior require measurements.

## Run

Capture a complete **uncached** scalar CSV as in [Expert cache replay](REPLAY.md). Preserve its original model hash, build revision and command. Use the same model for directory offsets. Run this tool separately from any page-cache or I/O measurement because it opens the model metadata with buffered reads.

```sh
python3 -B scripts/replay_native_cache.py "$MODEL" routes.csv \
  --origin captured --page-bytes 16384 --resident-bank 0 \
  --expert-cache-mib 2048 --preload-limit-mib 4096 \
  --available-mib 6144 > native-replay.json
python3 -B tests/replay_native_cache_test.py
```

The example assumes bank 0 resident, all other banks paged, and 6144 MiB available **after** preload at cache configuration time. Substitute the observed target OS page size, bank residency and memory sample. Repeat `--resident-bank ID` for each preloaded bank. Omitting that flag pages every bank. Use `--origin synthetic` for generated traces. The JSON hashes the CSV, the model header and directory, and all three simulation scripts. Verify the full model payload independently.

The tool reuses the v2 directory checks and CSV rules from the capture utilities. It accepts uniform aligned Qwen4 HQ2, HQ3 or HQ4 routed experts. The default 40 layers, 256 experts and top 8 can be overridden for tests. An optional MTP pair must have the same expert lengths and count. MTP banks participate in budget sharing even though scalar traces contain no MTP requests.

## Interpret the receipt

- Each resident bank costs its size rounded up to whole MiB. The grant is the minimum of the request, remaining preload limit, sampled memory above 2568 MiB and the native interface limit. Each eligible paged gate/up bank gets an equal whole-byte share. Its down projection must also be paged. Shares too small to hold a pair go unused.
- Each LP64 mapping uses a 104-byte header and 40 bytes per slot. The payload begins on a 4096-byte boundary and each projection rounds up independently to that alignment. The budget rounds down and mapping rounds up to OS pages. Capacity is also capped by the number of gate/up projections that fit in the owner bank.
- For capacity N, the set count S is ceil(N/8). An access uses floor(bank-relative gate/up offset divided by one gate/up projection length) modulo S. Set i contains slots i, i+S, i+2S and so on below N. Least recently used replacement operates independently in each set. The validated unique spans let one layer and expert ID identify a pair for the lifetime of a single model.
- `cold` starts empty at the first scalar row. `repeat` reuses that state for a second pass in identical order. Each pass reports separate counter deltas for configured banks. `misses` counts admitted fills. A configured owner with a resident down projection records a bypass and reads only gate/up. A bank with zero slots contributes reads without native counters. Logical bytes count only paged expert projections.
- `global_lru` pools the actual slot count across all banks and sets. `offline_cold_floor` uses that same total capacity with perfect future knowledge and optional admission. Both controls keep the same resident projections and charge fixed reads for mixed-residency pairs. They can reuse otherwise stranded slots, including MTP-only slots. The offline result bounds cold misses for equal-size pairs under these assumptions. LRU can perform better or worse than a partitioned cache.

The serial model assumes each claim completes before the next, successful fills, no trimming or reconfiguration and one generation per bank. Concurrent workers can bypass busy slots, reorder claims or evict different entries. Observed syscall order with caching disabled is only one possible order. Real prefill may warm the cache before decode. Compare measured counter **deltas** over the same requests, accounting for these differences. This simulator omits dense, embedding and Engram reads, temporary scratch, speculative decoding and physical device behavior.

## Fixture evidence

The tests use the successful serial portion of the native `tests/expert_cache.c` fixture. Its two HQ3 slots occupy 2,572,288 bytes on a 16 KiB host. The order 0, 1, 0, 2, 0, 1 yields two hits, four admissions, two evictions and eight reads. The native fixture also forces a concurrent duplicate with two extra reads and later injects a failure. Those events are outside the serial replay. Another test splits nine slots into sets of five and four. Moving five even keys to the smaller set drops cold hits from five to zero over two rounds, while global LRU retains all five. Both examples are synthetic.
