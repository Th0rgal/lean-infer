#!/usr/bin/env python3
"""Stream a local, pinned Qwen4 BF16 checkpoint through the WikiText diagnostic."""
import argparse
import json
import shutil
import struct
import sys
import time
from pathlib import Path

import safetensors
import torch
import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen

from quality import positions, read_tokens, windows
from quality_bf16 import check_ids, digest, write_matrix

INDEX = "model.safetensors.index.json"
PREFIX = "model.language_model."
TEXT_SHA256 = "9971cc81cf2e5429c48844a0e64b1b32f333486d28d9407a17f76aad3e1b761a"
TOKENS_SHA256 = "f2637866b2783397da8ab3a81fb51bfd52269a1d4ff148fa07dee7536c198246"
PINS = {
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    INDEX: "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
}


# LFS object digests from Qwen/Qwen4-35B-A3B revision c93e56b88723044caa5fb44d752795e41f7a0cc8.
SHARDS = {
    "model-00001-of-00033.safetensors": "8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980",
    "model-00002-of-00033.safetensors": "d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb",
    "model-00003-of-00033.safetensors": "cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71",
    "model-00004-of-00033.safetensors": "04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be",
    "model-00005-of-00033.safetensors": "41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044",
    "model-00006-of-00033.safetensors": "d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce",
    "model-00007-of-00033.safetensors": "0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751",
    "model-00008-of-00033.safetensors": "c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779",
    "model-00009-of-00033.safetensors": "e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640",
    "model-00010-of-00033.safetensors": "5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017",
    "model-00011-of-00033.safetensors": "fffcdb3f48d07ba205a2c268e33de09fdbe8e6f84134a84f61c2f24bba984e81",
    "model-00012-of-00033.safetensors": "40d540e2978e05d088f83514012da5d0af293fc93bfb6805922915eddc41bbfd",
    "model-00013-of-00033.safetensors": "9f0e53b093e383e5094d78776288912ddd6f22cb455ae11911167e207d6f6561",
    "model-00014-of-00033.safetensors": "b90ae5dfa42b65d406537bf7325bf66e2458e535271c8988b259ee7705d56cb0",
    "model-00015-of-00033.safetensors": "c7981bd332476b6f129b9b06a082b5200792eaa23c78a8f66c45c78b601c93e0",
    "model-00016-of-00033.safetensors": "d16bc0f0645b20b3e69b62c9b0ad70464cf4507158da52af3d4a41dbcea16eb6",
    "model-00017-of-00033.safetensors": "29ff0d4b9865f8f3eb8f9b880838d694784f2d30e073ce9778db59d221be74bb",
    "model-00018-of-00033.safetensors": "a09b09057cdb1621da2715158b94b9f90ba69aec5ca7e2e854fdd0ef7e3bab2a",
    "model-00019-of-00033.safetensors": "3aef173e0c7d7d9d57cad34ca7fd8ddf25cd388d954b66584351a1cbe1477ee8",
    "model-00020-of-00033.safetensors": "5fe2bf09c2b79565ba1e7ca0b9073696b2c7f640c4fbae14ea764b7e1cfaee29",
    "model-00021-of-00033.safetensors": "3ce355340220964cec43e80402abdead97509ced363795275813aa17111f0607",
    "model-00022-of-00033.safetensors": "f3c4b078e4cbe7922797294fbabe4a2c9d53c86dce2f1248a7efbbe6e1120e84",
    "model-00023-of-00033.safetensors": "87a0ffac7540780cd412f98ffffd4036b1f944699bd59c8fea445e3f24eac4a4",
    "model-00024-of-00033.safetensors": "47f2123ba0debbacf836e9eba9c14b41455f1ffb9a290e55938900f8436a4285",
    "model-00025-of-00033.safetensors": "6431fbd1cc52602fb46e742c2a216522212ed3ba4cebc157a107b0251bcb86be",
    "model-00026-of-00033.safetensors": "8c23f517390f25e7c0055f106d3e62617f36a8e8155c4b11564d1ff1713baba8",
    "model-00027-of-00033.safetensors": "eaa49b3fea36f5f95493041e681e93bb87b593a5e96d64a852cc7200bb0c2f3a",
    "model-00028-of-00033.safetensors": "bc0b4441e9367b0bac72c40d5dc34ae289237c9bb9890f1c7d5e74f87f655990",
    "model-00029-of-00033.safetensors": "52b574aedde474bc0628d10f5ba200cc7940ae6827ca9925ec438ef0fc058e4c",
    "model-00030-of-00033.safetensors": "e740b7b0c20952d7b1469da82fe041473f8e5527b93f71781b4c894050ffc865",
    "model-00031-of-00033.safetensors": "666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3",
    "model-00032-of-00033.safetensors": "38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24",
    "model-00033-of-00033.safetensors": "2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e"
}


class Weights:
    def __init__(self, root):
        self.files = {k: root / v for k, v in json.loads((root / INDEX).read_text())["weight_map"].items()}

    def open(self, key):
        return safetensors.safe_open(self.files[key], framework="pt", device="cpu", backend="mmap")

    def assign(self, module, prefix, device):
        # The destination is a meta module. Check the header before moving any tensor.
        state = {}
        for name, template in module.state_dict().items():
            key = prefix + name
            with self.open(key) as f:
                view = f.get_slice(key)
                # The pinned snapshot has only BF16 weights and I64 n-gram buffers.
                # Reject other source precisions instead of rounding during transfer.
                expected = "BF16" if template.is_floating_point() else "I64"
                if tuple(view.get_shape()) != template.shape or view.get_dtype() != expected:
                    raise ValueError(f"{key}: wrong tensor shape or dtype")
                state[name] = f.get_tensor(key).to(device=device)
        module.load_state_dict(state, strict=True, assign=True)
        if any(buffer.is_meta for buffer in module.buffers()):
            raise ValueError(f"{prefix}: uninitialized meta buffer")
        return module.eval()


class SparseEmbedding(torch.nn.Module):
    """Match the official dim-0 concatenation in numeric shard order."""

    def __init__(self, weights, prefix, parts, shape):
        super().__init__()
        self.weights = weights
        self.rows, self.cols = shape
        self.weight = torch.empty(0, dtype=torch.bfloat16, device="cpu")  # HF placement hint
        self.spans = []
        start = 0
        for i in range(parts):
            key = f"{prefix}shard_{i}.weight"
            with weights.open(key) as f:
                view = f.get_slice(key)
                count, width = view.get_shape()
                if count <= 0 or width != self.cols or view.get_dtype() != "BF16":
                    raise ValueError(f"{key}: wrong PLE shard shape or dtype")
                self.spans.append((start, start + count, key))
                start += count
        if start != self.rows:
            raise ValueError("PLE row count mismatch")

    def forward(self, ids):
        flat = ids.to("cpu").flatten()
        if (flat < 0).any() or (flat >= self.rows).any():
            raise ValueError("PLE index outside table")
        result = self.weight.new_empty((flat.numel(), self.cols))
        for lo, hi, key in self.spans:
            keep = (flat >= lo) & (flat < hi)
            if keep.any():
                with self.weights.open(key) as f:
                    result[keep] = f.get_tensor(key).index_select(0, flat[keep] - lo)
        return result.view(*ids.shape, self.cols).to(ids.device)


def inputs(config, weights, device, tokens, plan):
    # Qwen4MoeTextModel.forward, restricted to unpadded input with no cache.
    with torch.device("meta"):
        embed = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    weights.assign(embed, PREFIX + "embed_tokens.", device)
    rope = qwen.Qwen4MoeTextRotaryEmbedding(config).to(device)
    states, args = [], []
    for base, _, n in plan:
        ids = torch.tensor([list(tokens[base:base+n])], device=device)
        x = embed(ids)
        pos = torch.arange(n, device=device).view(1, 1, n).expand(3, 1, n)
        masks = dict(config=config, inputs_embeds=x, attention_mask=None, cache=None)
        conv = qwen.create_recurrent_attention_mask(**masks)
        if conv is not None:
            raise ValueError("unexpected padding in reference inputs")
        args.append(dict(position_embeddings=rope(x, pos), ple_input_ids=ids,
                         attention_mask=qwen.create_compression_mask(**masks),
                         conv_mask=None, cache=None))
        states.append(x.repeat(1, 1, config.hc_count))
    return states, args


def decoder(config, weights, device, i):
    with torch.device("meta"):
        layer = qwen.Qwen4MoeTextDecoderLayer(config, i)
    prefix = f"{PREFIX}layers.{i}."
    if layer.ple is not None:
        ple = layer.ple.ple_embedding
        ple.ngram_embedding = SparseEmbedding(
            weights, prefix + "ple.ple_embedding.ngram_embedding.",
            config.split_ngram_parts, ple.ngram_embedding.weight.shape)
    return weights.assign(layer, prefix, device)


def write_routes(out, selected, cfg, plan):
    layers, k = cfg.num_hidden_layers, cfg.num_experts_per_tok
    if len(selected) != len(plan) * layers:
        raise ValueError("unexpected number of router observations")
    with (out / "routes.csv").open("x", encoding="ascii") as f:
        f.write("token,layer,expert,window,position,rank\n")
        token = 0
        for j, (_, _, n) in enumerate(plan):
            rows = selected[j::len(plan)]
            if any(row.shape != (n, k) or row.dtype != torch.long for row in rows):
                raise ValueError("unexpected router shape or dtype")
            for pos, by_layer in enumerate(torch.stack(rows, dim=1).tolist()):
                for layer, experts in enumerate(by_layer):
                    if len(set(experts)) != k or not 0 <= min(experts) <= max(experts) < cfg.num_experts:
                        raise ValueError("invalid or duplicate expert")
                    for rank, expert in enumerate(experts):
                        f.write(f"{token},{layer},{expert},{j},{pos},{rank}\n")
                token += 1


@torch.inference_mode()
def stream(config, weights, device, tokens, plan, out, routes=False):
    selected = []
    def record(module, inputs, outputs):
        selected.append(outputs[2].detach().cpu())
    states, args = inputs(config, weights, device, tokens, plan)
    for i in range(config.num_hidden_layers):
        layer = decoder(config, weights, device, i)
        hook = layer.mlp.gate.register_forward_hook(record) if routes else None
        for j, (_, _, n) in enumerate(plan):
            states[j] = layer(states[j], **args[j])
            write_matrix(out / f"layer-{i:03d}.f32", states[j], n, config.hidden_size * config.hc_count)
        if hook is not None:
            hook.remove()
        del layer
        print(f"layer {i + 1}/{config.num_hidden_layers} complete", file=sys.stderr, flush=True)

    if routes:
        write_routes(out, selected, config, plan)
    del args
    if device != "cpu":
        torch.cuda.empty_cache()
    with torch.device("meta"):
        mixer = qwen.Qwen4MoeTextGatedResidual(config, use_combine=False)
        head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    weights.assign(mixer, PREFIX + "hyper_connection_mixer.", device)
    weights.assign(head, "lm_head.", device)
    for state, (_, first, n) in zip(states, plan, strict=True):
        hidden = mixer(state)
        for start in range(first, n, 32):
            stop = min(start + 32, n)
            write_matrix(out / "logits.f32", head(hidden[:, start:stop]), stop - start, config.vocab_size)
    with (out / "targets.u32").open("wb") as target:
        for index in positions(plan):
            target.write(struct.pack("<I", index))


def validate_device(device, budget_mib):
    if device == "cpu":
        if budget_mib is not None:
            raise ValueError("--cuda-budget-mib requires cuda:N")
    elif (not device.startswith("cuda:") or not device[5:].isdigit()
          or budget_mib is None or budget_mib <= 0):
        raise ValueError("use cpu or cuda:N with a positive --cuda-budget-mib")


def prepare_device(device, budget_mib):
    validate_device(device, budget_mib)
    if device == "cpu":
        return {}
    if not torch.cuda.is_available() or int(device[5:]) >= torch.cuda.device_count():
        raise ValueError(f"unavailable CUDA device {device}")
    gpu = torch.device(device)
    torch.cuda.set_device(gpu)
    available, total = torch.cuda.mem_get_info(gpu)
    budget = budget_mib * 2**20
    if budget > available or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("insufficient free CUDA memory or BF16 support")
    torch.cuda.set_per_process_memory_fraction(budget / total, gpu)
    return dict(gpu=torch.cuda.get_device_name(gpu), cuda_budget_mib=budget_mib)


def capture(args):
    if transformers.__version__ != "5.27.1":
        raise ValueError("use transformers==5.27.1 for this reference")
    out = args.output
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("need a new output directory under an existing parent")
    device_info = prepare_device(args.device, args.cuda_budget_mib)
    root = args.checkpoint.resolve(strict=True)
    if any(digest(root / key) != sha for key, sha in PINS.items()):
        raise ValueError("unexpected Qwen4 tokenizer, config or shard index")
    if digest(args.tokens) != TOKENS_SHA256 or digest(args.text) != TEXT_SHA256:
        raise ValueError("expected the frozen corpus and first 4096 token IDs")
    cfg = qwen.Qwen4MoeTextConfig.from_pretrained(root, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    ids = read_tokens(args.tokens, cfg.vocab_size)
    plan = list(windows(len(ids), 512))
    targets = positions(plan)
    size = 4 * (len(ids) + len(targets) * (1 + cfg.vocab_size) +
                cfg.num_hidden_layers * cfg.hc_count * cfg.hidden_size * sum(n for _, _, n in plan))
    if args.routes:
        size += 48 * cfg.num_hidden_layers * cfg.num_experts_per_tok * sum(n for _, _, n in plan)
    if size > shutil.disk_usage(out.parent).free:
        raise ValueError(f"need a new output directory and {size} bytes of free disk")
    weights = Weights(root)
    if {p.name for p in weights.files.values()} != set(SHARDS):
        raise ValueError("unexpected indexed checkpoint shards")
    sources = set(weights.files.values()) | {p for p in root.iterdir() if p.suffix in (".json", ".model")}
    if not all(p.is_file() for p in sources):
        raise ValueError("incomplete checkpoint")
    manifest = dict(started_unix=time.time(), argv=sys.argv, python=sys.version,
                    torch=torch.__version__, transformers=transformers.__version__,
                    safetensors=safetensors.__version__, device=args.device,
                    threads=torch.get_num_threads(), layers=cfg.num_hidden_layers,
                    window=512, vocab=cfg.vocab_size, dtype="bfloat16",
                    text_sha256=digest(args.text), tokens_sha256=digest(args.tokens),
                    model_source_sha256=digest(Path(qwen.__file__)),
                    scripts_sha256={k: digest(Path(__file__).with_name(k)) for k in
                                    ("quality_stream.py", "quality.py", "quality_bf16.py")})
    tokenizer = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    check_ids(ids, tokenizer.encode(args.text.read_bytes().decode("utf-8"), add_special_tokens=False))
    manifest["tokenizer_class"] = type(tokenizer).__name__
    del tokenizer
    manifest["checkpoint_sha256"] = {p.name: digest(p) for p in sorted(sources)}
    for name, expected in SHARDS.items():
        if manifest["checkpoint_sha256"].get(name) != expected:
            raise ValueError(f"{name}: checkpoint SHA-256 mismatch")
    manifest.update(device_info)
    if args.device != "cpu" and torch.cuda.mem_get_info(args.device)[0] < args.cuda_budget_mib * 2**20:
        raise ValueError("insufficient free CUDA memory after checkpoint verification")
    out.mkdir()
    (out / "tokens.u32").write_bytes(args.tokens.read_bytes())
    stream(cfg, weights, args.device, ids, plan, out, args.routes)
    if args.routes:
        manifest.update(routes_sha256=digest(out / "routes.csv"),
                        routes_kind="teacher-forced BF16 top-k in router rank order")
    manifest.update(finished_unix=time.time())
    (out / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "complete").write_bytes(f"{len(targets)}\n".encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "text", "tokens", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--routes", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cuda-budget-mib", type=int)
    args = parser.parse_args()
    try:
        validate_device(args.device, args.cuda_budget_mib)
    except ValueError as exc:
        parser.error(str(exc))
    capture(args)


if __name__ == "__main__":
    main()
