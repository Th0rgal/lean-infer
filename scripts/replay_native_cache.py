#!/usr/bin/env python3
"""Replay scalar routes against the LP64 paged expert cache in serial claim order."""
import argparse
from array import array
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct

from replay_experts import (Cache, MIB, RESERVE_MIB, digest, expert_reads,
                            future_uses, load_routes, offline_misses)
from replay_strace import directory, require

HEADER, SLOT = 104, 40  # sizeof(ExpertCache), sizeof(ExpertSlot) on LP64


def metadata(model):
    with model.open("rb") as f:
        header = f.read(64)
        require(len(header) == 64, "short header")
        nb, nt = struct.unpack_from("<II", header, 16)
        n = nb * 32 + nt * 128
        require(0 < n <= 16 << 20, "invalid directory size")
        table = f.read(n)
        require(len(table) == n, "short directory")
    return nb, table, hashlib.sha256(header + table).hexdigest()


def geometry(model, layers, experts):
    # directory() checks the CRCs, spans and shapes but returns absolute offsets.
    # Cache indexing needs the original bank-relative offsets and MTP ownership.
    nb, table, sha = metadata(model)
    _, bits = directory(model, layers, experts)
    require(metadata(model)[2] == sha, "model metadata changed")
    banks = {bid: size for bid, _, _, _, _, size in
             struct.iter_unpack("<IIIIQQ", table[:32 * nb])}
    require(len(banks) <= 32, "model exceeds native bank table")
    entries = {name.rstrip(b"\0").decode("ascii"): (bid, offset, size)
               for name, bid, offset, size in
               struct.iter_unpack("<64s20xIQQ24x", table[32 * nb:])}
    pairs = []
    sizes = expert_reads(bits)
    for i in range(layers + 1):
        prefix = "mtp.l.moe" if i == layers else f"b.{i}.moe"
        gu, dn = (entries.get(prefix + ".exp_" + part) for part in ("gu", "dn"))
        if i == layers and gu is None and dn is None:
            continue
        require(gu and dn and (gu[2], dn[2]) == tuple(n * experts for n in sizes),
                "missing or nonuniform expert pair")
        pairs.append((gu[0], gu[1], dn[0], dn[1]))
    return banks, pairs, sizes, sha


def rounded(n, align):
    return (n + align - 1) // align * align


def allocation(share, bank_bytes, sizes, page):
    """Match cache_set_locked, including independent 4 KiB projection padding."""
    require(page in (4096, 16384, 65536), "unsupported OS page size")
    require(0 <= share < 2**63 and min(sizes) > 0 and bank_bytes >= sizes[0],
            "invalid LP64 allocation")
    stride = sum(rounded(n, 4096) for n in sizes)
    usable = share // page * page
    n = min(bank_bytes // sizes[0], max(0, usable - HEADER) // (stride + SLOT))
    payload = rounded(HEADER + n * SLOT, 4096)
    reserved = rounded(payload + n * stride, page) if n else 0
    require(reserved <= share, "mapping exceeds share")
    return dict(pairs=n, sets=(n + 7) // 8, reserved_bytes=reserved)


def plan(banks, pairs, sizes, resident, request, cap, free, page):
    require(set(resident) <= banks.keys() and len(set(resident)) == len(resident),
            "unknown or repeated resident bank")
    require(min(request, cap, free) >= 0, "negative memory parameter")
    used = sum(rounded(banks[b], MIB) // MIB for b in resident)
    require(used <= cap, "resident charge exceeds cumulative limit")
    budget = min(request, cap - used, max(0, free - RESERVE_MIB), 2**44 - 1) * MIB
    owners = sorted({g for g, _, d, _ in pairs if g not in resident and d not in resident})
    share = budget // len(owners) if owners else 0
    caches = {b: allocation(share, banks[b], sizes, page) for b in owners}
    return dict(resident_mib=used, budget_bytes=budget, share_bytes=share,
                reserved_bytes=sum(c["reserved_bytes"] for c in caches.values()),
                slots=sum(c["pairs"] for c in caches.values()), banks=caches)


class Native:
    """Lazy LRU sets for one generation. Occupied slots are idle between rows."""
    def __init__(self, banks, gu_bytes):
        self.banks = banks
        self.gu_bytes = gu_bytes
        self.sets = {}

    def claim(self, owner, gu, key, stats):
        bank = self.banks[owner]
        sets = bank["sets"]
        index = (gu // self.gu_bytes) % sets
        address = (owner, index)
        if address not in self.sets:
            # The shim scans index, index + sets, ... strictly below capacity.
            self.sets[address] = Cache(1 + (bank["pairs"] - 1 - index) // sets)
        ways = self.sets[address]
        full = len(ways.cold) == ways.capacity  # Cache with no protected segment
        hit = ways.access(key)
        stats["hits" if hit else "misses"] += 1
        stats["evictions"] += int(full and not hit)
        return hit


def replay(requests, tokens, experts, pairs, sizes, resident, layout):
    # Directory validation gives every (layer, expert) distinct pair spans.
    # Keep one global equal-size stream for the two fully associative controls.
    projected = [(0 if g in resident else sizes[0], 0 if d in resident else sizes[1])
                 for g, _, d, _ in pairs]
    eligible = array("I", (key for key in requests if projected[key // experts] == sizes))
    baseline = sum(sum(projected[k // experts]) for k in requests)
    reads = sum(sum(bool(n) for n in projected[k // experts]) for k in requests)
    pair_bytes = sum(sizes)

    def traffic(hits):
        total = baseline - hits * pair_bytes
        return dict(hits=hits, logical_reads=reads - hits * 2, expert_bytes=total,
                    expert_bytes_per_token=total / tokens)

    slots = layout["slots"]
    floor = offline_misses(future_uses(eligible), slots)
    result = dict(no_cache=traffic(0), eligible_requests=len(eligible),
                  offline_cold_floor=traffic(len(eligible) - floor))
    lru = Cache(slots)
    native = Native(layout["banks"], sizes[0])
    for phase in ("cold", "repeat"):
        stats = {b: Counter(hits=0, misses=0, evictions=0, bypasses=0)
                 for b, c in layout["banks"].items() if c["pairs"]}
        for key in requests:
            layer, expert = divmod(key, experts)
            owner, start, down, _ = pairs[layer]
            if owner not in stats:
                continue
            if down in resident:
                stats[owner]["bypasses"] += 1
            else:
                native.claim(owner, start + expert * sizes[0], key, stats[owner])
        for counters in stats.values():
            counters["logical_bytes_saved"] = pair_bytes * counters["hits"]
        result[phase] = dict(native=traffic(sum(c["hits"] for c in stats.values())),
                             banks=stats, global_lru=traffic(sum(lru.access(k) for k in eligible)))
    return result


def simulate(a):
    banks, pairs, sizes, sha = geometry(a.model, a.layers, a.experts)
    trace_sha = digest(a.trace)
    requests = load_routes(a.trace, a.layers, a.experts, a.top_k)
    require(trace_sha == digest(a.trace), "trace changed")
    tokens = len(requests) // (a.layers * a.top_k)
    layout = plan(banks, pairs, sizes, a.resident_bank, a.expert_cache_mib,
                  a.preload_limit_mib, a.available_mib, a.page_bytes)
    scripts = {name: digest(Path(__file__).with_name(name)) for name in
               ("replay_native_cache.py", "replay_experts.py", "replay_strace.py")}
    return dict(kind="serial-native-cache-simulation-v1", scripts_sha256=scripts,
                trace_sha256=trace_sha, model_header_directory_sha256=sha,
                parameters={k: v for k, v in vars(a).items() if k not in ("trace", "model")},
                tokens=tokens, requests=len(requests), read_sizes_bytes=sizes, layout=layout,
                **replay(requests, tokens, a.experts, pairs, sizes, a.resident_bank, layout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--origin", choices=("captured", "synthetic"), required=True)
    parser.add_argument("--resident-bank", type=int, action="append", default=[])
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--page-bytes", type=int, choices=(4096, 16384, 65536), required=True)
    parser.add_argument("--expert-cache-mib", type=int, required=True)
    parser.add_argument("--preload-limit-mib", type=int, required=True)
    parser.add_argument("--available-mib", type=int, required=True,
                        help="MemAvailable sampled AFTER bank preload")
    try:
        result = simulate(parser.parse_args())
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
