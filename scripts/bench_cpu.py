"""Diagnostic CPU phase runs on a shared Qwen4 chat token sequence."""
import argparse
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile

import bench
from bench import require
import llama_reference as reference

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "scripts/bench_tokens.lean"
SOURCES = ("checkpoint_sha256", "tokenizer_sha256", "engram_source_sha256")


def encode(cfg, lean, lib):
    tokenizer = cfg["artifacts"]["tokenizer"]
    require(bench.digest(tokenizer) == cfg["tokenizer_sha256"], "tokenizer digest mismatch")
    body = bench.chat_body(cfg, Path(cfg["prompt"]).read_bytes().decode("utf-8"))
    require(len(body) <= 262144, "prompt exceeds server body limit")
    olean = lib / "LeanInfer/Host/Tokenizer.olean"
    meta = dict(exporter_sha256=bench.digest(EXPORT), tokenizer_olean_sha256=bench.digest(olean),
                chat_body_sha256=bench.sha(body))
    with tempfile.TemporaryDirectory() as tmp:
        request, output = Path(tmp) / "body", Path(tmp) / "ids"
        request.write_bytes(body)
        search = os.pathsep.join(filter(None, (str(lib), os.getenv("LEAN_PATH"))))
        subprocess.run([lean, "-j1", "-M", "1024", "--run", EXPORT, tokenizer, request, output],
                       env=dict(os.environ, LEAN_PATH=search, LEAN_NUM_THREADS="1"),
                       check=True, stdout=sys.stderr, timeout=180)
        raw = output.read_bytes()
    require(raw and len(raw) % 4 == 0, "invalid encoder output")
    ids = [x for x, in struct.iter_unpack("<I", raw)]
    require(ids[0] == 248045 and ids[-2:] == [248068, 248069] and all(x < 248320 for x in ids),
            "expected Qwen4 chat without BOS and with reasoning disabled")
    meta.update(pp=len(ids), prompt_ids_sha256=bench.sha(raw))
    return ids, meta


def prepare(cfg, ref):
    bench.validate(cfg)
    require(cfg["engine"] == "linfer" and cfg["width"] == 1, "need a width-one linfer manifest")
    require(cfg["model_id"] == "qwen4-35b-a3b-linfer", "use canonical model alias")
    require(all(cfg[k] == ref[k] for k in SOURCES), "source checkpoint, tokenizer or Engram differs")
    require(not any(k.startswith(("LINFER_CUDA", "LLAMA_", "GGML_")) for k in os.environ),
            "unset accelerator and llama.cpp overrides")
    arch = {"aarch64": "arm64", "x86_64": "x86_64"}.get(platform.machine())
    require(arch and cfg["track"] == arch + "-cpu", "CPU track does not match host")
    args = iter(cfg["args"])
    seen = set()
    paging = ("--paged-moe", "--page-expert-banks")
    for flag in args:
        require(flag not in seen and flag in (*paging, "--preload-limit-mib", "--expert-cache-mib"),
                "unexpected or repeated linfer CPU option")
        seen.add(flag)
        if flag not in paging:
            value = next(args, "")
            require(value.isascii() and value.isdigit(), "invalid memory limit")
    if "--page-expert-banks" in seen:
        require("--paged-moe" not in seen and "--preload-limit-mib" in seen,
                "--page-expert-banks requires --preload-limit-mib and excludes --paged-moe")

    receipt = Path(ref["reference"])
    raw = receipt.read_bytes()
    build = bench.strict_json(raw)
    variant = build["variant"]
    require(build["stage"] == "tools" and build["complete"] is True and build["source_verified"] is True,
            "need a completed llama_reference.py tools build")
    require(reference.PINS.get(variant) == (build["revision"], build["tree"]), "unrecognized source pin")
    if variant == "tri-v2":
        require(build.get("patch_sha256") == reference.PATCH_SHA, "wrong patch")
    flags = build["configure"]
    for target in ("CUDA", "METAL", "VULKAN", "HEXAGON"):
        opts = [s for s in flags if s.startswith("-DGGML_" + target + "=")]
        require(opts == ["-DGGML_" + target + "=OFF"], "need CPU-only reference build")
    binary = receipt.parent / "cmake/bin/llama-server"
    require(bench.digest(binary) == build["binary_sha256"]["llama-server"], "reference binary mismatch")
    shard = Path(ref["model"])
    suffix = "-00001-of-00002.gguf"
    require(shard.name.endswith(suffix), "expected first of two Qwen4 GGUF shards")
    second = shard.with_name(shard.name[:-len(suffix)] + "-00002-of-00002.gguf")
    require(shard.is_file() and second.is_file() and not shard.samefile(second), "need both GGUF shards")

    # Copy only workload controls. Never transfer Lean's quality evidence to the reference.
    control = {k: cfg[k] for k in ("model_id", "hardware", "track", "budget_mib", "cpus", "prompt",
                                  "context", "pp", "tg", "width", "warmups", "repetitions", "timeout_s")}
    other = dict(control, **{k: ref[k] for k in SOURCES}, engine="llama.cpp", binary=str(binary),
                 expected_binary_sha256=build["binary_sha256"]["llama-server"],
                 variant=variant, revision=build["revision"], tree=build["tree"],
                 reference_sha256=bench.sha(raw), build_flags=json.dumps(flags),
                 quantization=ref["quantization"], artifacts=dict(model=str(shard), shard2=str(second)),
                 residency="GGUF mmap with lazy PLE", args=[
                     "-ngl", "0", "--no-op-offload", "--no-kv-offload", "--no-warmup",
                     "--no-cache-prompt", "--cache-ram", "0", "--no-context-shift",
                     "--lazy-mode", "on", "--batch-size", "64", "--ubatch-size", "64",
                     "--threads-batch", str(len(cfg["cpus"]))])
    bench.validate(other)
    return other


def run(cfg, ref, out, first, lean, lib):
    other = prepare(cfg, ref)
    ids, meta = encode(cfg, lean, lib)
    require(meta["pp"] == cfg["pp"], f"expected pp{cfg['pp']}, rendered {meta['pp']}")
    for source in (cfg, ref):
        require(source.get("prompt_ids_sha256", meta["prompt_ids_sha256"]) == meta["prompt_ids_sha256"],
                "prompt ID digest mismatch")
    plans = {"linfer": cfg, "llama.cpp": other}
    order = [first, "linfer" if first == "llama.cpp" else "llama.cpp"]
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema="linfer-cpu-pair-v1", complete=False, start=bench.utc(), order=order,
                  runner_sha256=bench.digest(__file__), prompt=meta,
                  linfer_pool_ceiling=min(16, os.sysconf("SC_NPROCESSORS_ONLN")),
                  llama_threads=len(cfg["cpus"]), runs={})
    with (out / "pair.json").open("x", encoding="utf-8") as file:
        def save():
            data = json.dumps(report, indent=2, allow_nan=False)
            file.seek(0)
            file.write(data + "\n")
            file.truncate()
            file.flush()

        try:
            save()
            for name in order:
                plan = dict(plans[name], prompt_ids_sha256=meta["prompt_ids_sha256"])
                result = dict(complete=False, start=bench.utc())
                report["runs"][name] = result
                bench.run(plan, result, save, matched=(meta["chat_body_sha256"], ids))
            rows = [s for r in report["runs"].values() for s in r["samples"]]
            report["same_output_text"] = len({s["output_sha256"] for s in rows}) == 1
            report["complete"] = True
        except Exception as exc:
            report["failure"] = str(exc)
            raise
        finally:
            report["end"] = bench.utc()
            save()
    return {name: {k: v for k, v in r["summary"].items() if k != "elapsed_ms"}
            for name, r in report["runs"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--lib", type=Path, default=ROOT / ".lake/build/lib/lean")
    actions = parser.add_subparsers(dest="action", required=True)
    count = actions.add_parser("count")
    count.add_argument("manifest", type=Path)
    pair = actions.add_parser("run")
    pair.add_argument("manifest", type=Path)
    pair.add_argument("reference_case", type=Path)
    pair.add_argument("output", type=Path)
    pair.add_argument("--first", choices=["linfer", "llama.cpp"], default="llama.cpp")
    args = parser.parse_args()
    cfg = bench.strict_json(args.manifest.read_bytes())
    if args.action == "count":
        result = encode(cfg, args.lean, args.lib)[1]
    else:
        result = run(cfg, bench.strict_json(args.reference_case.read_bytes()), args.output,
                     args.first, args.lean, args.lib)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, bench.HTTPException, subprocess.SubprocessError) as exc:
        sys.exit(f"CPU benchmark failed: {exc}")
