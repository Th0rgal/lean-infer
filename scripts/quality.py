#!/usr/bin/env python3
"""Replay teacher-forced logits independently of the model, tokenizer and runtime."""
import argparse
import array
import hashlib
import json
import math
import operator
import re
import sys
from pathlib import Path


def windows(count, width):
    """Yield (base, first scored input relative to base, number of inputs)."""
    if width < 2 or count < 2:
        raise ValueError("need a window and a corpus of at least two tokens")
    if count >= width >= 64:
        for i in range(count // width):
            yield i * width, width // 2, width - 1
    else:
        for base in range(0, count - 1, width - 1):
            yield base, 0, min(width - 1, count - base - 1)


def positions(plan):
    return [b + j + 1 for b, start, stop in plan for j in range(start, stop)]


def unpack(data, kind):
    result = array.array(kind)
    if result.itemsize != 4 or len(data) % 4:
        raise ValueError("expected 32-bit elements")
    result.frombytes(data)
    if sys.byteorder != "little":
        result.byteswap()
    return result


def read_tokens(path, vocab):
    ids = unpack(path.read_bytes(), "I")
    if len(ids) < 2 or vocab < 2 or max(ids) >= vocab:
        raise ValueError("invalid token count or token outside vocabulary")
    return ids


def rows(path, count, cols, hashes):
    if cols <= 0 or path.stat().st_size != count * cols * 4:
        raise ValueError(f"{path}: expected {count} rows of {cols} floats")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for i in range(count):
            data = f.read(cols * 4)
            digest.update(data)
            row = unpack(data, "f")
            if len(row) != cols or not all(map(math.isfinite, row)):
                raise ValueError(f"{path}: short or nonfinite row {i}")
            yield row
    hashes[path.name] = digest.hexdigest()


def nll(row, target):
    peak = max(row)
    value = (peak - row[target]) + math.log(math.fsum(math.exp(v - peak) for v in row))
    return value, row.index(peak)


def summarize(ids, plan, losses):
    reports = []
    offset = 0
    for b, start, stop in plan:
        end = offset + stop - start
        reports.append(dict(base=b, first_target=b + start + 1, last_target=b + stop,
                            scored=end - offset, ppl=math.exp(math.fsum(losses[offset:end]) / (end - offset)),
                            cumulative_ppl=math.exp(math.fsum(losses[:end]) / end)))
        offset = end
    if offset != len(losses):
        raise ValueError("loss count mismatch")
    mean = math.fsum(losses) / offset
    return dict(tokens=len(ids), scored=offset, mean_nll=mean, ppl=math.exp(mean), windows=reports)


def trace(root, ids, plan, vocab, hashes):
    targets = positions(plan)
    if (root / "complete").read_bytes() != f"{len(targets)}\n".encode():
        raise ValueError(f"{root}: invalid completion marker")
    for name, expected in (("tokens.u32", ids), ("targets.u32", targets)):
        data = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        if list(unpack(data, "I")) != list(expected):
            raise ValueError(f"{root / name}: token or target position mismatch")
    return rows(root / "logits.f32", len(targets), vocab, hashes)


def scores(roots, ids, plan, vocab):
    reports = [dict(sha256={}, nll=[], top1=[]) for _ in roots]
    streams = [trace(root, ids, plan, vocab, report["sha256"])
               for root, report in zip(roots, reports)]
    max_abs, worst, errors = -1.0, None, []
    for pos, *batch in zip(positions(plan), *streams, strict=True):
        for row, report in zip(batch, reports):
            loss, token = nll(row, ids[pos])
            report["nll"].append(loss)
            report["top1"].append(token)
        if len(batch) == 2:
            delta = list(map(operator.sub, *batch))
            peak = max(map(abs, delta))
            if peak > max_abs:
                max_abs, worst = peak, pos
            errors.append(dot(delta, delta) / vocab)
    for report in reports:
        report.update(summarize(ids, plan, report["nll"]))
    if errors:
        reports[1].update(max_abs_logit_error=max_abs, worst_logit_target=worst,
                          logit_rmse=math.sqrt(math.fsum(errors) / len(errors)))
    return reports


def dot(a, b):
    return math.fsum(map(operator.mul, a, b))


def cosine(a, b):
    aa, bb = dot(a, a), dot(b, b)
    if aa == 0 or bb == 0:
        raise ValueError("cosine undefined for zero-norm activation")
    return dot(a, b) / math.sqrt(aa * bb)


def compare_layers(ref, cand, plan, width, count, reports):
    if count == 0:
        return []
    names = [f"layer-{i:03d}.f32" for i in range(count)]
    for root in (ref, cand):
        if sorted(p.name for p in root.glob("layer-*.f32")) != names:
            raise ValueError(f"{root}: unexpected or missing layers")
    indices = [b + i for b, _, stop in plan for i in range(stop)]
    layers = []
    for name in names:
        streams = [rows(root / name, len(indices), width, report["sha256"])
                   for root, report in zip((ref, cand), reports, strict=True)]
        values = [cosine(x, y) for x, y in zip(*streams, strict=True)]
        worst = min(values)
        layers.append(dict(name=name, mean_cosine=math.fsum(values) / len(values),
                           min_cosine=worst, worst_input=indices[values.index(worst)],
                           below_0_9995=sum(x < 0.9995 for x in values)))
    return layers


def compare_log(path, report, width):
    """Check all cumulative markers, including order and off-by-one counts."""
    lines = path.read_text().splitlines()
    markers = [l for l in lines if l.startswith("[evalPerplexity]")]
    final = [l for l in lines if l.startswith("[linfer-serve] PPL=")]
    windows_ = report["windows"]
    n = len(windows_)
    expected = windows_ if n >= 2 and width >= 64 else []
    if len(markers) != len(expected) or len(final) != 1:
        raise ValueError("missing or duplicate PPL log markers")
    number = r"([0-9]+(?:\.[0-9]+)?)"
    total, errors = 0, []
    for i, (line, window) in enumerate(zip(markers, expected), 1):
        total += window["scored"]
        prefix = f"[evalPerplexity] [{i}/{n}] scored={total} ppl="
        match = re.fullmatch(re.escape(prefix) + number, line)
        if not match:
            raise ValueError(f"window {i}: invalid count or marker")
        errors.append(float(match[1]) - window["cumulative_ppl"])
    match = re.fullmatch(r"\[linfer-serve\] PPL=" + number +
                         rf" tokens={report['tokens']} window={width} elapsed_ms=[0-9]+", final[0])
    if not match:
        raise ValueError("final token count or window mismatch")
    return dict(log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                cumulative_ppl_delta=errors, final_ppl_delta=float(match[1]) - report["ppl"])


def evaluate(args):
    ids = read_tokens(args.tokens, args.vocab)
    plan = list(windows(len(ids), args.window))
    roots = [args.reference] + ([args.candidate] if args.candidate else [])
    reports = scores(roots, ids, plan, args.vocab)
    ref = reports[0]
    result = dict(protocol="linfer-ppl-v1", window=args.window, vocab=args.vocab, reference=ref)
    if args.candidate:
        cand = reports[1]
        delta = [y - x for x, y in zip(ref["nll"], cand["nll"], strict=True)]
        matches = [x == y for x, y in zip(ref["top1"], cand["top1"], strict=True)]
        worst = max(range(len(delta)), key=lambda i: abs(delta[i]))
        result.update(candidate=cand, mean_nll_delta=math.fsum(delta) / len(delta),
                      top1_agreement=sum(matches) / len(matches),
                      worst_target=positions(plan)[worst], worst_nll_delta=delta[worst],
                      layers_checked=args.layers,
                      layers=compare_layers(args.reference, args.candidate, plan,
                                            args.layer_width, args.layers, (ref, cand)))
    if args.log:
        result["log_vs_reference"] = compare_log(args.log, ref, args.window)
        if args.candidate:
            result["log_vs_candidate"] = compare_log(args.log, cand, args.window)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--log", type=Path, help="linfer-serve --ppl-eval stdout and stderr")
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--layer-width", type=int, default=8192)
    args = parser.parse_args()
    if args.layers < 0 or args.layers and not args.candidate:
        parser.error("--layers needs a candidate and a nonnegative layer count")
    try:
        print(json.dumps(evaluate(args), allow_nan=False, indent=2))
    except (ValueError, OSError, OverflowError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
