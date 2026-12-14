#!/usr/bin/env python3
"""Capture one independently evaluated, local BF16 causal LM with PyTorch."""
import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
from pathlib import Path

from quality import read_tokens, windows


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_ids(ids, official):
    if len(official) < len(ids):
        raise ValueError("official tokenizer returned too few tokens")
    for pos, (x, y) in enumerate(zip(ids, official)):
        if x != y:
            raise ValueError(f"tokenizer mismatch at {pos}: lean={x}, reference={y}")


def write_matrix(path, tensor, rows, cols):
    if tuple(tensor.shape[:2]) != (1, rows) or tensor.numel() != rows * cols:
        raise ValueError(f"{path}: unexpected tensor shape {tensor.shape}")
    matrix = tensor.detach().reshape(rows, cols).float().cpu().contiguous().numpy()
    with path.open("ab") as f:
        matrix.astype("<f4", copy=False).tofile(f)


def capture(args):
    import torch
    import transformers

    ids = read_tokens(args.tokens, args.vocab)
    plan = list(windows(len(ids), args.window))
    ckpt = args.checkpoint.resolve(strict=True)
    if not ckpt.is_dir():
        raise ValueError("checkpoint must be a local directory")
    sources = [p for p in ckpt.iterdir() if p.is_file() and
               p.suffix in (".safetensors", ".json", ".model", ".py", ".txt")]
    if not any(p.suffix == ".safetensors" for p in sources):
        raise ValueError("no local safetensors found")
    size = 4 * (len(ids) + sum((n - first) * (1 + args.vocab) for _, first, n in plan))
    if args.layer_path:
        size += 4 * args.layers * args.layer_width * sum(n for _, _, n in plan)
    if size > shutil.disk_usage(args.output.parent).free:
        raise ValueError(f"capture requires at least {size} bytes of free disk")
    manifest = dict(started_unix=time.time(), argv=sys.argv, python=sys.version,
                    torch=torch.__version__, transformers=transformers.__version__,
                    device=args.device, dtype="bfloat16", window=args.window, vocab=args.vocab,
                    checkpoint_sha256={p.name: digest(p) for p in sorted(sources)},
                    text_sha256=digest(args.text), tokens_sha256=digest(args.tokens),
                    script_sha256=digest(Path(__file__)),
                    scorer_sha256=digest(Path(__file__).with_name("quality.py")))
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(ckpt, **options)
    text = args.text.read_bytes().decode("utf-8")
    check_ids(ids, tokenizer.encode(text, add_special_tokens=False))
    if args.device.startswith("cuda"):
        device = torch.device(args.device)
        available, total = torch.cuda.mem_get_info(device)
        budget = args.cuda_budget_mib * 2**20
        weights = sum(p.stat().st_size for p in sources if p.suffix == ".safetensors")
        if not weights < budget <= available:
            raise ValueError(f"CUDA budget {budget} incompatible with {weights} shard bytes "
                             f"and {available} available bytes")
        torch.cuda.set_per_process_memory_fraction(budget / total, device)
        manifest["gpu"] = torch.cuda.get_device_name(device)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        ckpt, **options, use_safetensors=True, torch_dtype=torch.bfloat16,
        device_map={"": args.device}, attn_implementation="eager").eval()
    if model.dtype != torch.bfloat16:
        raise ValueError(f"unexpected model dtype {model.dtype}")
    out = args.output
    out.mkdir()
    (out / "tokens.u32").write_bytes(args.tokens.read_bytes())
    # Explicit hooks avoid ambiguity about the final normalization of hidden_states.
    layer_list = list(model.get_submodule(args.layer_path)) if args.layer_path else []
    if args.layer_path and len(layer_list) != args.layers:
        raise ValueError("reference layer count mismatch")
    with torch.inference_mode(), (out / "targets.u32").open("wb") as positions:
        for base, first, n in plan:
            seen = set()

            def record(index):
                def hook(module, inputs, output):
                    if index in seen:
                        raise ValueError(f"layer {index} executed twice")
                    seen.add(index)
                    value = output[0] if isinstance(output, tuple) else output
                    write_matrix(out / f"layer-{index:03d}.f32", value, n, args.layer_width)
                return hook

            hooks = [layer.register_forward_hook(record(i)) for i, layer in enumerate(layer_list)]
            try:
                input_ids = torch.tensor([list(ids[base:base+n])], device=args.device)
                logits = model(input_ids=input_ids, use_cache=False, return_dict=True).logits
                if tuple(logits.shape) != (1, n, args.vocab) or len(seen) != len(layer_list):
                    raise ValueError("incomplete or unexpected reference output")
                write_matrix(out / "logits.f32", logits[:, first:], n - first, args.vocab)
                del logits
            finally:
                for hook in hooks:
                    hook.remove()
            for row in range(first, n):
                positions.write(struct.pack("<I", base + row + 1))
    manifest.update(finished_unix=time.time(), model_class=type(model).__name__,
                    tokenizer_class=type(tokenizer).__name__, layers=len(layer_list))
    (out / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "complete").write_bytes(f"{sum(n - first for _, first, n in plan)}\n".encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "text", "tokens", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", required=True, help="cpu or cuda:N")
    parser.add_argument("--cuda-budget-mib", type=int)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--layer-path", help="e.g. model.layers, after verifying the block boundary")
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--layer-width", type=int, default=8192)
    args = parser.parse_args()
    if args.output.exists() or args.layers < 1 or args.layer_width < 1:
        parser.error("output must be new and layer dimensions positive")
    if args.device != "cpu" and not args.device.startswith("cuda:"):
        parser.error("--device must be cpu or cuda:N")
    if args.device.startswith("cuda:") and not args.cuda_budget_mib:
        parser.error("set --cuda-budget-mib to the allocated CUDA memory budget")
    capture(args)


if __name__ == "__main__":
    main()
