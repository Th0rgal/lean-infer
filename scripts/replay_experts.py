#!/usr/bin/env python3
"""Replay scalar MoE routes. All cache and I/O results are simulations."""
import argparse
from array import array
from collections import OrderedDict
import csv
import hashlib
import heapq
import json
from pathlib import Path

MIB = 1 << 20
SYSTEM_MIB = 16 * 1024
RESERVE_MIB = 2560 + 8  # headroom plus staging, as in BANK_PRELOAD.md


def load_routes(path, layers, experts, top_k):
    """Encode layer-local expert IDs into a compact request stream."""
    if min(layers, experts, top_k) < 1 or top_k > experts or layers * experts > 2**32:
        raise ValueError("invalid layer, expert or top-k geometry")
    requests = array("I")
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src, strict=True)
        header = next(reader, [])
        fields = ("token", "layer", "expert")
        if not set(fields).issubset(header) or len(set(header)) != len(header):
            raise ValueError("expected unique columns including token,layer,expert")
        columns = [header.index(field) for field in fields]
        seen = set()
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"line {reader.line_num}: wrong column count")
            token, layer, expert = (int(row[i]) for i in columns)
            if (token, layer) != divmod(len(requests) // top_k, layers):
                raise ValueError(f"line {reader.line_num}: missing or unordered token/layer")
            if len(requests) % top_k == 0:
                seen.clear()
            if not 0 <= expert < experts or expert in seen:
                raise ValueError(f"line {reader.line_num}: invalid or repeated expert")
            seen.add(expert)
            requests.append(layer * experts + expert)
    if not requests or len(requests) % (layers * top_k):
        raise ValueError("empty or incomplete trace")
    return requests


def expert_reads(bits):
    # Qwen4 2048 hidden, 512 intermediate, 64x64 tiles with 64 fp16 scales.
    tile_bytes = 512 * bits + 128
    return (32 * 16 * tile_bytes, 32 * 8 * tile_bytes)  # gate+up, down


def io_ns(misses, reads, bandwidth_mb_s, latency_us, depth):
    """FCFS admission, latency in parallel, one shared transfer bus per layer."""
    slots = [0] * min(depth, misses * len(reads))
    bus = 0
    for i, size in enumerate(reads * misses):
        slot = i % len(slots)
        transfer = (size * 1000 + bandwidth_mb_s - 1) // bandwidth_mb_s
        bus = max(bus, slots[slot] + 1000 * latency_us) + transfer
        slots[slot] = bus
    return bus


def future_uses(requests):
    end = len(requests)
    future = array("Q", [end]) * end
    last = {}
    for i in reversed(range(end)):
        key = requests[i]
        future[i] = last.get(key, end)
        last[key] = i
    return future


def offline_misses(future, capacity):
    """Optimal cold misses with equal-sized entries and optional admission.

    Each entry is identified by its next request index. Retain the nearest
    future uses, bypassing the just-read entry if it would be evicted first.
    Stale heap entries are past indices so they never win an eviction.
    """
    retained = set()
    heap = []
    misses = 0
    for i, nxt in enumerate(future):
        if i in retained:
            retained.remove(i)
        else:
            misses += 1
        if nxt < len(future):
            retained.add(nxt)
            heapq.heappush(heap, -nxt)
            if len(retained) > capacity:
                retained.remove(-heapq.heappop(heap))
        if len(heap) > 2 * capacity:
            heap = [-pos for pos in retained]
            heapq.heapify(heap)
    return misses


class Cache:
    """LRU with an optional protected segment for reused expert pairs."""
    def __init__(self, capacity, protected=0):
        if not (0 <= protected < capacity or capacity == protected == 0):
            raise ValueError("nonempty cache needs at least one probationary slot")
        self.capacity = capacity
        self.protected = protected
        self.hot = OrderedDict()
        self.cold = OrderedDict()

    def access(self, key):
        if not self.capacity:
            return False
        if key in self.hot:
            self.hot.move_to_end(key)
            return True
        if key in self.cold:
            del self.cold[key]
            self.hot[key] = None
            if len(self.hot) > self.protected:
                self.cold[self.hot.popitem(last=False)[0]] = None
            return True
        if len(self.hot) + len(self.cold) == self.capacity:
            self.cold.popitem(last=False)
        self.cold[key] = None
        return False


def replay(requests, cache, top_k, tokens, reads, layer_times):
    hist = [0] * (top_k + 1)
    group = 0
    for i, key in enumerate(requests, 1):
        group += not cache.access(key)
        if i % top_k == 0:
            hist[group] += 1
            group = 0
    misses = sum(i * count for i, count in enumerate(hist))
    return {
        "layer_miss_histogram": hist,
        "misses": misses,
        "reads": misses * len(reads),
        "hit_fraction": 1 - misses / len(requests),
        "expert_bytes_per_token": misses * sum(reads) / tokens,
        "io_ms_per_token": sum(t * n for t, n in zip(layer_times, hist)) / tokens / 1e6,
    }


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def simulate(a):
    if min(a.base_mib, a.workspace_mib, a.latency_us) < 0:
        raise ValueError("memory charges and latency must be nonnegative")
    if min(a.bandwidth_mb_s, a.queue_depth) < 1:
        raise ValueError("bandwidth and queue depth must be positive")
    if any(not 0 < available <= SYSTEM_MIB for available in a.available_mib):
        raise ValueError("available memory outside 16 GiB system")
    trace_hash = digest(a.trace)
    requests = load_routes(a.trace, a.layers, a.experts, a.top_k)
    if digest(a.trace) != trace_hash:
        raise ValueError("trace changed while loading")
    tokens = len(requests) // (a.layers * a.top_k)
    reads = expert_reads(a.bits)
    times = [io_ns(i, reads, a.bandwidth_mb_s, a.latency_us, a.queue_depth)
             for i in range(a.top_k + 1)]
    future = future_uses(requests)
    scenarios = []
    for available in a.available_mib:
        free = available - RESERVE_MIB - a.base_mib - a.workspace_mib
        row = {"available_mib": available, "fits_fixed_costs": free >= 0}
        scenarios.append(row)
        if free < 0:
            continue
        slots = min(free * MIB // sum(reads), a.layers * a.experts)
        floor = offline_misses(future, slots)
        row.update(cache_slots=slots, cold_min_misses=floor,
                   cold_min_expert_bytes_per_token=floor * sum(reads) / tokens)
        for name, protected in (("lru", 0), ("segmented_lru", slots * 4 // 5)):
            cache = Cache(slots, protected)
            row[name] = {state: replay(requests, cache, a.top_k, tokens, reads, times)
                         for state in ("cold", "repeat")}
    return {
        "kind": "scalar-expert-simulation-v1",
        "trace_sha256": trace_hash,
        "script_sha256": digest(Path(__file__)),
        "parameters": {k: v for k, v in vars(a).items() if k != "trace"},
        "system_mib": SYSTEM_MIB,
        "reserve_mib": RESERVE_MIB,
        "tokens": tokens,
        "requests": len(requests),
        "read_sizes_bytes": reads,
        "no_cache": replay(requests, Cache(0), a.top_k, tokens, reads, times),
        "scenarios": scenarios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--origin", choices=["synthetic", "captured"], required=True)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--bits", type=int, choices=[2, 3, 4], default=3)
    parser.add_argument("--available-mib", type=int, nargs="+", default=list(range(4096, 10241, 1024)))
    parser.add_argument("--base-mib", type=int, default=1935, help="resident non-expert bank charge")
    parser.add_argument("--workspace-mib", type=int, default=512, help="other memory charges")
    parser.add_argument("--bandwidth-mb-s", type=int, default=2000, help="decimal MB/s")
    parser.add_argument("--latency-us", type=int, default=100)
    parser.add_argument("--queue-depth", type=int, default=8)
    try:
        result = simulate(parser.parse_args())
    except (ValueError, OSError, csv.Error) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
