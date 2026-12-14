#!/usr/bin/env python3
"""Build a legacy imatrix from eight training-only Qwen4 BF16 windows."""
import argparse
import contextlib
import json
from pathlib import Path
import struct
import sys
import time
import zipfile

import torch

from quality_corpus import PREPROCESSOR, checked
import quality_stream as qs

MEMBER = "wikitext-2-raw/wiki.train.raw"
TRAIN = "6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57"
TEXT = "5312e9e1271c287132d8f2efa889b5be227729821beb82758f8fb8709367afe7"
TOKENS = "46c783a4cae3a6955b2fe8b89058c0e9c87e7c195da9cc1056d1efc99f4a2179"


def train_ids(archive, script, tokenizer):
    # Only open this member. The raw split digest is independent of the zip layout.
    with zipfile.ZipFile(archive) as z:
        if z.namelist().count(MEMBER) != 1 or z.getinfo(MEMBER).file_size != 10940747:
            raise ValueError("unexpected training split member or size")
        raw = checked(z.read(MEMBER), TRAIN, "training split")
    namespace = {}
    exec(compile(checked(script, PREPROCESSOR, "lm-eval preprocessor"),
                 "preprocess_wikitext.py", "exec"), namespace)
    text = namespace["wikitext_detokenizer"]({"page": raw.decode("utf-8")})
    checked(text.encode("utf-8"), TEXT, "detokenized training split")
    ids = tokenizer.encode(text[:65536], add_special_tokens=False)[:4096]
    if len(ids) != 4096:
        raise ValueError("incomplete training prefix")
    checked(struct.pack("<4096I", *ids), TOKENS, "training token IDs")
    return ids


class Imatrix:
    """Stream little-endian sums and token counts for parseImatrixLegacy."""

    def __init__(self, file):
        self.file = file
        self.names = set()
        file.write(struct.pack("<I", 0))

    def add(self, name, count, sum2):
        values = sum2.float()
        if (name in self.names or not 1 <= len(name) <= 1024 or values.ndim != 1
                or not values.numel() or count < 0 or not torch.isfinite(values).all()
                or (values < 0).any() or (not count and values.any())):
            raise ValueError(f"{name}: invalid importance vector")
        self.names.add(name)
        self.file.write(struct.pack("<I", len(name)) + name.encode("ascii"))
        self.file.write(struct.pack("<II", count, values.numel()))
        self.file.write(values.numpy().astype("<f4", copy=False).tobytes())

    def finish(self):
        if not self.names:
            raise ValueError("empty calibration")
        self.file.seek(0)
        self.file.write(struct.pack("<I", len(self.names)))


def squares(x):
    return x.reshape(-1, x.shape[-1]).to(device="cpu", dtype=torch.float64).square()


class Routed:
    def __init__(self, cfg):
        self.k = cfg.num_experts_per_tok
        self.counts = torch.zeros(cfg.num_experts, dtype=torch.long)
        self.sums = torch.zeros(cfg.num_experts, cfg.hidden_size, dtype=torch.float64)
        self.down_counts = torch.zeros_like(self.counts)
        self.down = torch.zeros(cfg.num_experts, cfg.moe_intermediate_size, dtype=torch.float64)

    def record_down(self, experts, args):
        # Replay the eager expert's gate/up in its original dtype and row order.
        # Use the actual expert inputs rather than recomputing router decisions.
        x, ids, _ = args
        if ids.shape != (len(x), self.k) or ids.dtype != torch.long:
            raise ValueError("unexpected expert inputs")
        mask = torch.nn.functional.one_hot(ids, len(self.counts)).permute(2, 1, 0)
        for e in ids.unique().tolist():
            _, rows = torch.where(mask[e])
            gate, up = torch.nn.functional.linear(x[rows], experts.gate_up_proj[e]).chunk(2, dim=-1)
            inputs = squares(experts.act_fn(gate) * up)
            self.down_counts[e] += len(inputs)
            self.down[e] += inputs.sum(dim=0)

    def record(self, module, args, outputs):
        x2 = squares(args[0])
        ids = outputs[2].cpu()
        if (ids.shape != (len(x2), self.k) or ids.dtype != torch.long
                or (ids < 0).any() or (ids >= len(self.counts)).any()
                or (ids.sort(dim=1).values.diff(dim=1) == 0).any()
                or not torch.isfinite(outputs[0]).all() or not torch.isfinite(outputs[1]).all()):
            raise ValueError("invalid calibration router output")
        self.counts += ids.flatten().bincount(minlength=len(self.counts))
        for column in ids.unbind(dim=1):
            self.sums.index_add_(0, column, x2)


@contextlib.contextmanager
def observe(module, prefix, rows, writer):
    stats = {}

    def record(name, width):
        stats[name] = [0, torch.zeros(width, dtype=torch.float64)]

        def hook(layer, args):
            x2 = squares(args[0])
            stats[name][0] += len(x2)
            stats[name][1] += x2.sum(dim=0)
        return hook

    with contextlib.ExitStack() as stack:
        for path, child in module.named_modules():
            if isinstance(child, (torch.nn.Linear, qs.qwen.Qwen4MoeTextTopKRouter)):
                hook = record(prefix + path + ".weight", child.weight.shape[1])
                stack.enter_context(child.register_forward_pre_hook(hook))
        yield
    for name, (count, sum2) in stats.items():
        if count != rows:
            raise ValueError(f"{name}: incomplete calibration rows")
        writer.add(name, count, sum2)


@torch.inference_mode()
def calibrate(cfg, weights, device, tokens, width, path):
    if not tokens or width <= 0 or len(tokens) % width:
        raise ValueError("expected complete calibration windows")
    plan = [(start, 0, width) for start in range(0, len(tokens), width)]
    states, args = qs.inputs(cfg, weights, device, tokens, plan)
    counts = []
    with path.open("xb") as file:
        writer = Imatrix(file)
        for i in range(cfg.num_hidden_layers):
            prefix = f"{qs.PREFIX}layers.{i}."
            layer = qs.decoder(cfg, weights, device, i)
            routes = Routed(cfg)
            with (observe(layer, prefix, len(tokens), writer),
                  layer.mlp.gate.register_forward_hook(routes.record),
                  layer.mlp.experts.register_forward_pre_hook(routes.record_down)):
                for j, kwargs in enumerate(args):
                    states[j] = layer(states[j], **kwargs)
            if int(routes.counts.sum()) != len(tokens) * cfg.num_experts_per_tok:
                raise ValueError("missing expert routes")
            if not torch.equal(routes.down_counts, routes.counts):
                raise ValueError("expert down-projection counts disagree with router")
            counts.append(routes.counts.tolist())
            for e, count in enumerate(counts[-1]):
                writer.add(f"{prefix}mlp.experts.{e}.gate_up_proj", count, routes.sums[e])
                writer.add(f"{prefix}mlp.experts.{e}.down_proj", count, routes.down[e])
            del routes, layer
            print(f"calibrated {i + 1}/{cfg.num_hidden_layers}", file=sys.stderr, flush=True)

        with torch.device("meta"):
            mixer = qs.qwen.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        prefix = qs.PREFIX + "hyper_connection_mixer."
        weights.assign(mixer, prefix, device)
        with observe(mixer, prefix, len(tokens), writer):
            head = torch.zeros(cfg.hidden_size, dtype=torch.float64)
            rows = 0
            for x in states:
                x2 = squares(mixer(x))
                rows += len(x2)
                head += x2.sum(dim=0)
            if rows != len(tokens):
                raise ValueError("incomplete lm_head input rows")
            writer.add("lm_head.weight", len(tokens), head)
        writer.finish()
    return dict(entries=len(writer.names), expert_counts=counts)


def capture(args):
    if qs.transformers.__version__ != "5.27.1":
        raise ValueError("use transformers==5.27.1")
    out = args.output
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("need a new output directory under an existing parent")
    started = time.time()
    device = qs.prepare_device(args.device, args.cuda_budget_mib)
    root = args.checkpoint.resolve(strict=True)
    if any(qs.digest(root / key) != sha for key, sha in qs.PINS.items()):
        raise ValueError("unexpected Qwen4 tokenizer, config or shard index")
    cfg = qs.qwen.Qwen4MoeTextConfig.from_pretrained(root, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    tokenizer = qs.transformers.AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    tokens = train_ids(args.archive, args.preprocessor.read_bytes(), tokenizer)
    del tokenizer
    weights = qs.Weights(root)
    if {p.name for p in weights.files.values()} != set(qs.SHARDS):
        raise ValueError("unexpected checkpoint shards")
    for key, sha in qs.SHARDS.items():
        if qs.digest(root / key) != sha:
            raise ValueError(f"{key}: checkpoint SHA-256 mismatch")
    if args.device != "cpu" and torch.cuda.mem_get_info(args.device)[0] < args.cuda_budget_mib * 2**20:
        raise ValueError("insufficient free CUDA memory after checkpoint verification")
    out.mkdir()
    temp = out / "imatrix.partial"
    stats = calibrate(cfg, weights, args.device, tokens, 512, temp)
    manifest = dict(started_unix=started, finished_unix=time.time(), argv=sys.argv,
                    python=sys.version, torch=torch.__version__, threads=torch.get_num_threads(),
                    transformers=qs.transformers.__version__, safetensors=qs.safetensors.__version__,
                    device=args.device, dtype="bfloat16", corpus_member=MEMBER,
                    raw_sha256=TRAIN, text_sha256=TEXT, preprocessor_sha256=PREPROCESSOR,
                    tokens_sha256=TOKENS, windows=8, width=512, inputs=len(tokens),
                    checkpoint_sha256={**qs.PINS, **qs.SHARDS}, imatrix_sha256=qs.digest(temp),
                    model_source_sha256=qs.digest(Path(qs.qwen.__file__)),
                    scripts_sha256={k: qs.digest(Path(__file__).with_name(k)) for k in
                                    ("quality_calibrate.py", "quality_stream.py", "quality_corpus.py",
                                     "quality_bf16.py", "quality.py")}, **stats, **device)
    (out / "calibration.json").write_text(json.dumps(manifest, indent=2) + "\n")
    temp.rename(out / "imatrix.dat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "archive", "preprocessor", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cuda-budget-mib", type=int)
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
