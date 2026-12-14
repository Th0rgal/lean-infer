#!/usr/bin/env python3
"""Extract width-one Qwen4 decode routes from a single Linux pread64 trace."""
import argparse
from bisect import bisect_right
import json
import os
from pathlib import Path
import re
import struct
import sys
import zlib

from replay_experts import expert_reads


def require(condition, message):
    if not condition:
        raise ValueError(message)


def directory(model, layers=40, experts=256):
    """Check v2 metadata and index the independently paged weight ranges."""
    with model.open("rb") as f:
        header = f.read(64)
        require(len(header) == 64, "short header")
        magic, version, flags, nb, nt, base, reserved, hcrc, dcrc = struct.unpack(
            "<8sIIIIQ24sII", header)
        require((magic, version, flags, reserved) == (b"LEANINFR", 2, 0, bytes(24))
                and zlib.crc32(header[:56]) == hcrc, "invalid header")
        length = 32 * nb + 128 * nt
        require(0 < length <= 16 << 20 and base >= 64 + length and base % 4096 == 0,
                "invalid directory size")
        data = f.read(length)
        require(len(data) == length and zlib.crc32(data) == dcrc, "invalid directory CRC")
        file_bytes = os.fstat(f.fileno()).st_size
    banks = {}
    for bank, tag, _, _, off, size in struct.iter_unpack("<IIIIQQ", data[:32 * nb]):
        require(bank not in banks and tag <= 1 and off % 4096 == 0
                and base <= off < off + size <= file_bytes, "invalid bank")
        banks[bank] = (off, size)
    entries = {}
    for raw, _, fmt, _, rows, cols, bank, off, size in struct.iter_unpack(
            "<64sIH2xIIIIQQ24x", data[32 * nb:]):
        name = raw.rstrip(b"\0").decode("ascii")
        require(name and "\0" not in name and name not in entries and bank in banks
                and 0 < size and off + size <= banks[bank][1], "invalid tensor entry")
        start = banks[bank][0] + off
        entries[name] = (start, start + size, fmt, rows, cols)
    end = 0
    for start, stop, *_ in sorted(entries.values()):
        require(start >= end, "overlapping tensor ranges")
        end = stop
    require("tok_embd" in entries, "missing embedding tensor")
    start, stop, fmt, rows, cols = entries["tok_embd"]
    embed_read = 32 * (512 * (2, 3, 4, 8)[fmt] + 128) if fmt <= 3 else 0
    require(embed_read and cols == 2048 and (rows + 63) // 64 * embed_read == stop - start,
            "unsupported embedding")
    # Dense tensors can share the embedding's first and last 4 KiB pages.
    pad = start % 4096
    spans = [(start - pad, stop - pad, embed_read, -1, "embedding", bool(pad))]
    formats = set()
    for name, (start, stop, fmt, rows, cols) in entries.items():
        match = re.fullmatch(r"b\.(\d+)\.moe\.exp_(gu|dn)", name)
        if not match:
            continue
        layer, part = int(match[1]), match[2]
        require(layer < layers and fmt <= 2, "unsupported routed expert")
        formats.add(fmt)
        size = expert_reads(fmt + 2)[part == "dn"]
        shape = (1024, 2048) if part == "gu" else (2048, 512)
        require((rows, cols) == (shape[0] * experts, shape[1])
                and stop - start == size * experts, "wrong expert geometry")
        require(start % 4096 == 0, "unaligned routed experts")
        spans.append((start, stop, size, layer, part, False))
    require(len(formats) == 1 and len(spans) == layers * 2 + 1 and
            len({(s[3], s[4]) for s in spans}) == len(spans), "incomplete or mixed routes")
    return sorted(spans), formats.pop() + 2


def model_reads(lines, model_path):
    """Yield the syscall entry order index, TID, offset and byte count at completion."""
    pending = {}
    for num, line in enumerate(lines, 1):
        m = re.fullmatch(r"(\d+)\s+(.+)", line.rstrip())
        require(m, f"line {num}: expected strace -f -o")
        tid, call = m.groups()
        if call.startswith("<... pread64 resumed>"):
            require(tid in pending, f"line {num}: unexpected resume")
            index, prefix = pending.pop(tid)
            call = prefix + call[len("<... pread64 resumed>"):]
        else:
            require(tid not in pending and call.startswith("pread64("),
                    f"line {num}: unexpected syscall")
            if call.endswith(" <unfinished ...>"):
                pending[tid] = (num, call[:-len(" <unfinished ...>")])
                continue
            index = num
        descriptor = re.match(r'pread64\(\d+<([^>]+)>,\s*', call)
        require(descriptor, f"line {num}: expected annotated fd with -yy")
        if descriptor[1] != model_path:
            continue
        fields = re.fullmatch(r'pread64\(\d+<([^>]+)>,\s*""\.\.\.,\s*(\d+),\s*(\d+)\)\s+= (\d+)', call)
        require(fields, f"line {num}: expected complete pread64 with -s 0 -yy")
        _, count, off, result = fields.groups()
        require(int(count) > 0 and result == count, f"line {num}: short model read")
        yield index, tid, int(off), int(count)
    require(not pending, "unfinished syscall at EOF")


def route_groups(lines, model_path, spans):
    starts = [s[0] for s in spans]
    pending, order = {}, {}
    group = None
    for index, tid, off, count in model_reads(lines, model_path):
        i = bisect_right(starts, off) - 1
        if i + 1 < len(spans):
            limit = starts[i + 1] + 4096 * spans[i + 1][-1]
            require(off + count <= limit, "crossing read")
        if i < 0 or off >= spans[i][1]:
            continue
        start, _, size, layer, part, shared = spans[i]
        if shared and off == start and count == 4096:
            continue  # preceding tensor fits entirely within the shared page
        require(count == size + shared * 4096 and (off - start) % size == 0,
                "partial or coalesced read")
        if layer != group:
            require(not pending, "missing down projection")
            if group is not None:
                yield group, sorted(order, key=order.get)
            group, order = layer, {}
        eid = (off - start) // size
        if part == "embedding":
            order[index] = index
        elif part == "gu":
            require(tid not in pending and eid not in order, "repeated gate/up projection")
            pending[tid] = eid
            order[eid] = index
        else:
            require(pending.pop(tid, None) == eid, "unpaired down projection")
    require(not pending, "missing final down projection")
    if group is not None:
        yield group, sorted(order, key=order.get)


def decode(groups, response, layers=40, experts=256, top_k=8):
    usage, stats = response["usage"], response["linfer_telemetry"]
    prompt, emitted = usage["prompt_tokens"], usage["completion_tokens"]
    steps = stats["mtp_steps"]
    require(all(type(x) is int and x > 0 for x in (prompt, emitted, steps)) and
            steps in (emitted - 1, emitted) and
            type(stats["mtp_accepted"]) is int and stats["mtp_accepted"] == 0,
            "expected one nonempty width-one response")
    groups = iter(groups)
    routes = []
    prefill = (prompt + 63) // 64
    for batch in range(prefill + steps):
        width = min(64, prompt - batch * 64) if batch < prefill else 1
        marker, ids = next(groups, (None, []))
        require(marker == -1 and len(ids) == width, f"batch {batch}: incorrect embedding count")
        for layer in range(layers):
            observed, ids = next(groups, (None, []))
            require(observed == layer and top_k <= len(ids) <= min(width * top_k, experts),
                    f"batch {batch} layer {layer}: missing or ambiguous routes")
            if batch >= prefill:
                routes.extend((batch - prefill, layer, eid) for eid in ids)
    require(next(groups, None) is None, "additional batches or requests")
    return routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reads", type=Path)
    parser.add_argument("response", type=Path)
    parser.add_argument("--model-path", help="absolute model path recorded by strace")
    parser.add_argument("--mtp-width", required=True, choices=["1"])
    a = parser.parse_args()
    try:
        model_path = a.model_path or str(a.model.resolve())
        spans, bits = directory(a.model)
        response = json.loads(a.response.read_text(encoding="utf-8"))
        with a.reads.open(encoding="utf-8") as f:
            routes = decode(route_groups(f, model_path, spans), response)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(f"Replay with --bits {bits} --origin captured", file=sys.stderr)
    print("token,layer,expert")
    for row in routes:
        print(*row, sep=",")


if __name__ == "__main__":
    main()
