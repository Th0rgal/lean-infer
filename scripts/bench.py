#!/usr/bin/env python3
"""Measure a dedicated local chat server. See BENCHMARKS.md for the protocol."""
import argparse
from datetime import datetime, timezone
import errno
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import math
import mmap
import os
from pathlib import Path
import platform
import re
import socket
import statistics
import subprocess
import sys
import time


def strict_json(data):
    value = json.loads(data)
    # Reject NaN, infinities and numeric overflow (e.g. 1e999) before receipt mutation.
    json.dumps(value, allow_nan=False)
    return value


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_digest(path):
    """Avoid filling the page cache with weights before a memory-constrained run."""
    h = hashlib.sha256()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP):
            raise OSError(exc.errno, "artifact filesystem requires O_DIRECT support", path) from exc
        raise
    try:
        size = os.fstat(fd).st_size
        require(size > 0, "empty artifact")
        with mmap.mmap(-1, 4 << 20) as buffer:
            while size:
                n = os.readv(fd, [buffer])
                require(n == min(size, len(buffer)), "short artifact read")
                h.update(memoryview(buffer)[:n])
                size -= n
    finally:
        os.close(fd)
    return h.hexdigest()


def natural(n):
    return type(n) is int and n >= 0


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def validate(cfg):
    require(cfg["engine"] in ("linfer", "llama.cpp"), "unsupported engine")
    require(re.fullmatch("[0-9a-f]{40}", cfg["revision"]), "need full commit ID")
    for field in ("model_id", "quantization", "build_flags", "hardware", "residency", "track"):
        require(isinstance(cfg[field], str) and cfg[field].strip(), field)
    for field in ("checkpoint_sha256", "tokenizer_sha256", "engram_source_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", cfg[field]), field)
    for field in ("pp", "tg", "context", "budget_mib", "repetitions", "width", "timeout_s"):
        require(natural(cfg[field]) and cfg[field] > 0, field)
    require(natural(cfg["warmups"]), "warmups")
    require(cfg["width"] <= 8 and cfg["tg"] < 4096, "width or decode length")
    require(cfg["pp"] + cfg["tg"] + 1 <= cfg["context"], "context too short")
    cpus = cfg["cpus"]
    require(isinstance(cpus, list) and cpus and all(map(natural, cpus))
            and cpus == sorted(set(cpus)), "need sorted, unique CPU IDs")
    for args in (cfg["args"], cfg.get("mtp_args", [])):
        require(isinstance(args, list) and all(isinstance(a, str) and a for a in args), "args")
    for field in ("binary", "prompt"):
        require(isinstance(cfg[field], str) and cfg[field].strip(), field)
    if "prompt_ids_sha256" in cfg:
        require(re.fullmatch("[0-9a-f]{64}", cfg["prompt_ids_sha256"]), "invalid prompt digest")
    require(isinstance(cfg["artifacts"], dict) and
            all(isinstance(v, str) and v.strip() for v in cfg["artifacts"].values()), "invalid artifacts")
    require(cfg["artifacts"].get("model"), "missing model")
    require(bool(cfg.get("mtp_args")) == (cfg["engine"] == "llama.cpp" and cfg["width"] > 1),
            "only llama.cpp at width > 1 requires mtp_args")
    if cfg["engine"] == "linfer":
        require(cfg["artifacts"].get("engram") and cfg["artifacts"].get("tokenizer"),
                "linfer requires tokenizer and Engram")
    if cfg.get("quality") is not None:
        q = cfg["quality"]
        require(q["ppl_ceiling_exclusive"] == 5.25, "Qwen4 release protocol requires PPL < 5.25")
        require(positive(q["ppl"]) and q["ppl"] >= 1, "invalid PPL")
        for field in ("protocol_sha256", "receipt_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", q[field]), field)


def command(cfg, port):
    # All arguments are public receipt data. No shell, authorization headers or proxies.
    reserved = {"--host", "--port", "-m", "--model", "--alias", "-a", "--tokenizer",
                "--engram", "--mtp-width", "--prefix-entries", "--ctx-size", "-c",
                "--threads", "-t", "--parallel", "-np", "--api-key", "--api-key-file"}
    extra = cfg["args"] + cfg.get("mtp_args", [])
    for arg in extra:
        require(arg.split("=")[0] not in reserved, "reserved server option")
    files = cfg["artifacts"]
    args = [cfg["binary"], "--host", "127.0.0.1", "--port", str(port),
            "--model", files["model"]]
    if cfg["engine"] == "linfer":
        args += ["--engram", files["engram"], "--tokenizer", files["tokenizer"],
                 "--prefix-entries", "0", "--mtp-width", str(cfg["width"])]
    else:
        args += ["--alias", cfg["model_id"], "--ctx-size", str(cfg["context"]),
                 "--threads", str(len(cfg["cpus"])), "--parallel", "1"]
    return args + extra


def request(port, path, timeout, body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST" if body else "GET", path, body=body,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status == 503 and path == "/health":
            return None
        require(response.status == 200, f"{path} returned {response.status}")
        data = strict_json(response.read())
        require(isinstance(data, dict) and "error" not in data, "invalid server response")
        return data
    finally:
        connection.close()


def validate_health(cfg, health):
    require(isinstance(health, dict), "invalid health")
    require(health.get("status") == "ok", "server not ready")
    if cfg["engine"] == "linfer":
        require(health["model_ready"] is True and health["tokenizer_ready"] is True,
                "loopback or missing tokenizer")
        require(natural(health["prefix_cache_entries"]) and health["prefix_cache_entries"] == 0, "prefix cache enabled")
        require(health["cdsp_ready"] is False, "unexpected CDSP path")


def ready(server, cfg, port):
    deadline = time.monotonic() + cfg["timeout_s"]
    while time.monotonic() < deadline:
        require(server.poll() is None, "server exited during startup")
        try:
            health = request(port, "/health", min(5, cfg["timeout_s"]))
        except (ConnectionError, TimeoutError, HTTPException):
            health = None
        if health is not None:
            validate_health(cfg, health)
            return health
        time.sleep(0.25)
    raise TimeoutError("server startup timed out")


def stats(pid):
    proc = Path("/proc") / str(pid)
    out = {}
    for file, fields in (("io", ("read_bytes", "syscr")), ("status", ("VmHWM",))):
        try:
            for line in (proc / file).read_text().splitlines():
                key, value = line.split(":", 1)
                if key in fields:
                    out[key] = int(value.split()[0])
        except OSError:
            pass
    return out


def validate_mtp(cfg, timing):
    steps, accepted = timing["mtp_steps"], timing["mtp_accepted"]
    # Runtime.lean clamps w to min(effWidth, rem + 1), including the final step.
    require(natural(steps) and 1 <= steps <= cfg["tg"] and natural(accepted)
            and accepted <= steps * (cfg["width"] - 1)
            and cfg["tg"] <= steps + accepted <= cfg["tg"] + 1, "invalid MTP counters")


def validate_drafts(cfg, sample, *, comparison):
    limit = cfg["width"] - 1
    if cfg["engine"] == "linfer":
        validate_mtp(cfg, sample)
        if "mtp_drafted" not in sample:  # Older servers report accepted tokens only.
            require(not comparison or cfg["width"] == 1, "missing linfer draft evidence")
            return
        attempted, accepted = sample["mtp_drafted"], sample["mtp_accepted"]
        # With actual drafting each step consumes at least one output.
        # The remaining decode slots bound that step's draft length.
        steps = sample["mtp_steps"]
        maximum = sum(min(limit, cfg["tg"] - i) for i in range(steps))
        require(natural(attempted) and (attempted == 0 or steps <= attempted <= maximum),
                "drafts inconsistent with steps or width")
    else:
        if "draft_n" not in sample and "draft_n_accepted" not in sample:
            require(not comparison or cfg["width"] == 1, "missing llama.cpp draft evidence")
            return
        attempted, accepted = sample.get("draft_n"), sample.get("draft_n_accepted")
    require(natural(attempted) and natural(accepted) and accepted <= attempted, "invalid draft counts")
    require(cfg["width"] != 1 or attempted == 0, "unexpected speculation at width 1")
    if comparison and cfg["width"] > 1:
        require(0 < attempted <= cfg["tg"] * limit, "drafts missing or exceed width")


def verify_reference_options(cfg):
    # These are the Qwen4 options in both LLAMA_REFERENCE.md pins. Allow
    # alternative fork conventions for raw runs only. The CLI normalizes '_'.
    for arg in cfg["args"]:
        name = arg.split("=")[0].replace("_", "-")
        require(name not in ("--spec-type", "--spec-draft-n-max")
                and not name.startswith("--spec-synth-"), "conflicting or synthetic speculation")
    if cfg["width"] > 1:
        require(cfg["mtp_args"] == ["--spec-type", "draft-mtp", "--spec-draft-n-max",
                                     str(cfg["width"] - 1)], "need pinned draft-mtp options for width")


def parse(cfg, data, *, text_completion=False):
    require(data["model"] == cfg["model_id"], "model mismatch")
    usage = data["usage"]
    pp, count = usage["prompt_tokens"], usage["completion_tokens"]
    require(natural(pp) and pp == cfg["pp"], f"expected pp{cfg['pp']}, observed {pp}")
    require(natural(count) and count == cfg["tg"] + 1, f"early stop or truncated output ({count})")
    require(natural(usage["total_tokens"]) and usage["total_tokens"] == pp + count, "inconsistent token totals")
    details = usage.get("prompt_tokens_details")
    require(details is None or isinstance(details, dict), "invalid prompt details")
    cached = (details or {}).get("cached_tokens", 0)
    require(natural(cached) and cached == 0, "prompt cache hit")
    require(len(data["choices"]) == 1, "expected one completion")
    choice = data["choices"][0]
    require(choice["finish_reason"] in ("stop", "length"), "failed completion")
    if text_completion:
        require(cfg["engine"] == "llama.cpp" and choice["finish_reason"] == "length",
                "expected llama.cpp length stop")
        require(data.get("timings") is not None and "cache_n" in data["timings"],
                "missing evaluated prompt evidence")
        content = choice["text"]
    else:
        require(isinstance(choice["message"], dict) and
                all(choice["message"].get(k) in (None, "") for k in ("reasoning_content", "reasoning")),
                "unexpected reasoning tokens")
        content = choice["message"]["content"]
    require(isinstance(content, str) and content, "empty completion")
    timing = {"prefill_ms": None, "decode_ms": None, "mtp_steps": None, "mtp_accepted": None}
    if cfg["engine"] == "linfer":
        timing = {k: data["linfer_telemetry"][k] for k in timing}
        if "mtp_drafted" in data["linfer_telemetry"]:
            timing["mtp_drafted"] = data["linfer_telemetry"]["mtp_drafted"]
    elif data.get("timings") is not None:
        t = data["timings"]
        require(isinstance(t, dict) and all(natural(x) for x in
                (t["prompt_n"], t["predicted_n"], t.get("cache_n", 0))), "invalid timing counts")
        require(t["prompt_n"] == pp and t.get("cache_n", 0) == 0, "prompt reuse or timing mismatch")
        require(t["predicted_n"] == count, "llama.cpp prediction count mismatch")
        timing.update(prefill_ms=t["prompt_ms"], decode_ms=t["predicted_ms"])
        timing.update({k: t[k] for k in ("draft_n", "draft_n_accepted") if k in t})
    validate_drafts(cfg, timing, comparison=False)
    if cfg["engine"] == "linfer" or data.get("timings") is not None:
        require(positive(timing["prefill_ms"]) and positive(timing["decode_ms"]), "invalid timings")
    return dict(prompt_tokens=pp, completion_tokens=count, output_sha256=sha(content.encode()), **timing)


def measure(server, cfg, port, body, endpoint):
    before = stats(server.pid)
    started = utc()
    start = time.monotonic_ns()
    response = request(port, endpoint, cfg["timeout_s"], body)
    elapsed = (time.monotonic_ns() - start) / 1e6
    after = stats(server.pid)
    require(server.poll() is None, "server terminated during benchmark")
    sample = parse(cfg, response, text_completion=endpoint == "/v1/completions")
    sample.update(start=started, elapsed_ms=elapsed, process_peak_kib=after.get("VmHWM"))
    for name in ("read_bytes", "syscr"):
        sample[name] = None
        if name in before and name in after:
            require(after[name] >= before[name], f"{name} counter reset")
            sample[name] = after[name] - before[name]
    return sample


def chat_body(cfg, prompt):
    require(prompt.strip(), "empty prompt")
    payload = dict(model=cfg["model_id"], max_tokens=cfg["tg"] + 1, stream=False,
                   temperature=0, cache_prompt=False, enable_thinking=False,
                   chat_template_kwargs={"enable_thinking": False},
                   messages=[{"role": "user", "content": prompt}])
    return json.dumps(payload, ensure_ascii=False).encode()


def run(cfg, receipt, save, *, matched=None):
    validate(cfg)
    command(cfg, 0)  # Reject reserved flags before copying argv into the receipt.
    require(hasattr(os, "sched_getaffinity") and hasattr(os, "O_DIRECT")
            and set(cfg["cpus"]) <= os.sched_getaffinity(0), "need Linux and available CPUs")
    prompt = Path(cfg["prompt"]).read_bytes().decode("utf-8")
    require(not any(k.startswith(("LLAMA_ARG_", "GGML_")) for k in os.environ),
            "unset LLAMA_ARG_* and GGML_* overrides")
    body = chat_body(cfg, prompt)
    endpoint = "/v1/chat/completions"
    if matched is not None:
        chat_hash, ids = matched
        require(sha(body) == chat_hash and len(ids) == cfg["pp"], "matched prompt changed")
        if cfg["engine"] == "llama.cpp":
            endpoint = "/v1/completions"
            body = json.dumps(dict(model=cfg["model_id"], prompt=ids, max_tokens=cfg["tg"] + 1,
                                   temperature=0, stream=False, cache_prompt=False)).encode()
        receipt.update(schema="linfer-cpu-phase-v1", endpoint=endpoint)
    require(len(body) <= 262144, "prompt exceeds server body limit")
    receipt.update(config=cfg, prompt_sha256=sha(prompt.encode()), request_sha256=sha(body),
                   binary_sha256=digest(cfg["binary"]),
                   artifacts={k: artifact_digest(v) for k, v in cfg["artifacts"].items()},
                   system=platform.platform(), machine=platform.machine(),
                   cwd=os.getcwd(), environment={k: os.getenv(k) for k in (
                       "OMP_NUM_THREADS", "OMP_PROC_BIND", "CUDA_VISIBLE_DEVICES",
                       "CUDA_DEVICE_ORDER", "OPENBLAS_NUM_THREADS", "LEAN_NUM_THREADS")},
                   host=platform.node(), python=platform.python_version(),
                   harness_sha256=digest(__file__), samples=[], warmups=[])
    if cfg["engine"] == "linfer":
        require(receipt["artifacts"]["tokenizer"] == cfg["tokenizer_sha256"], "tokenizer mismatch")
    if "expected_binary_sha256" in cfg:
        require(receipt["binary_sha256"] == cfg["expected_binary_sha256"], "unexpected binary digest")
    save()
    # With zero warmups each repetition is the first inference on a fresh process.
    for _ in range(1 if cfg["warmups"] else cfg["repetitions"]):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        argv = command(cfg, port)
        entry = {"command": argv, "start": utc()}
        receipt.setdefault("servers", []).append(entry)
        save()
        start = time.monotonic_ns()
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=sys.stderr,
                              preexec_fn=lambda: os.sched_setaffinity(0, cfg["cpus"])) as server:
            try:
                entry["health"] = ready(server, cfg, port)
                entry["startup_ms"] = (time.monotonic_ns() - start) / 1e6
                entry["affinity"] = sorted(os.sched_getaffinity(server.pid))
                require(entry["affinity"] == cfg["cpus"], "server changed CPU affinity")
                save()
                for key, n in (("warmups", cfg["warmups"]),
                               ("samples", cfg["repetitions"] if cfg["warmups"] else 1)):
                    for _ in range(n):
                        receipt[key].append(measure(server, cfg, port, body, endpoint))
                        save()
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
    receipt.update(end=utc(), summary=summary(receipt), complete=True)
    save()


def summary(receipt):
    cfg = receipt["config"]
    rows = receipt["samples"]
    require(len(rows) == cfg["repetitions"], "incomplete sample series")
    columns = {"elapsed_ms": [s["elapsed_ms"] for s in rows]}
    require(all(map(positive, columns["elapsed_ms"])), "invalid elapsed time")
    for label, size in (("prefill", cfg["pp"]), ("decode", cfg["tg"])):
        durations = [s[label + "_ms"] for s in rows]
        if all(map(positive, durations)):
            columns[label + "_ms"] = durations
            columns[label + "_tok_s"] = [1000 * size / t for t in durations]
    return {key: dict(median=statistics.median(v), p95=sorted(v)[math.ceil(.95 * len(v)) - 1],
                      variance=statistics.pvariance(v)) for key, v in columns.items()}


def compare(base, candidate):
    """Compare only like workloads with pinned tokenization and quality evidence."""
    shared = ("checkpoint_sha256", "tokenizer_sha256", "engram_source_sha256", "hardware", "track", "residency",
              "budget_mib", "context", "cpus", "width", "pp", "tg", "warmups", "repetitions")
    for r in (base, candidate):
        cfg = r["config"]
        validate(cfg)
        command(cfg, 0)
        if cfg["engine"] == "llama.cpp":
            verify_reference_options(cfg)
        require(r["complete"] is True and natural(r["schema"]) and r["schema"] == 1, "incomplete or incompatible receipt")
        require(cfg["repetitions"] >= 3, "at least three samples required")
        require(cfg.get("quality") and cfg.get("prompt_ids_sha256"), "missing quality or token evidence")
        require(re.fullmatch("[0-9a-f]{64}", cfg["prompt_ids_sha256"]), "invalid token digest")
        require(set(r["artifacts"]) == set(cfg["artifacts"]), "artifact list changed")
        for value in [r["binary_sha256"], r["harness_sha256"], r["prompt_sha256"],
                      r["request_sha256"], *r["artifacts"].values()]:
            require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid digest")
        if "tokenizer" in r["artifacts"] or cfg["engine"] == "linfer":
            require(r["artifacts"]["tokenizer"] == cfg["tokenizer_sha256"], "tokenizer mismatch")
        require(len(r["servers"]) == (1 if cfg["warmups"] else cfg["repetitions"]), "server count")
        for server in r["servers"]:
            argv = server["command"]
            port = int(argv[4])
            require(0 < port < 65536 and argv == command(cfg, port), "command mismatch")
            validate_health(cfg, server["health"])
            require(server["affinity"] == cfg["cpus"] and all(map(natural, server["affinity"])),
                    "affinity mismatch")
        require(len(r["warmups"]) == cfg["warmups"], "incomplete warmups")
        for sample in r["warmups"] + r["samples"]:
            require(isinstance(sample["output_sha256"], str) and
                    re.fullmatch("[0-9a-f]{64}", sample["output_sha256"]), "invalid output digest")
            require(natural(sample["prompt_tokens"]) and natural(sample["completion_tokens"])
                    and sample["prompt_tokens"] == cfg["pp"] and sample["completion_tokens"] == cfg["tg"] + 1,
                    "inconsistent token counts")
            validate_drafts(cfg, sample, comparison=True)
            require(positive(sample["prefill_ms"]) and positive(sample["decode_ms"]),
                    "server timing evidence required")
        require(summary(r) == r["summary"], "inconsistent summary")
    for key in ("host", "system", "machine", "environment", "harness_sha256", "prompt_sha256"):
        require(base[key] == candidate[key], f"mismatched {key}")
    a, b = base["config"], candidate["config"]
    for key in (*shared, "prompt_ids_sha256"):
        require(a[key] == b[key], f"mismatched {key}")
    require(a["quality"]["protocol_sha256"] == b["quality"]["protocol_sha256"],
            "mismatched quality protocol")
    require(a["quality"]["ppl"] < a["quality"]["ppl_ceiling_exclusive"] and
            b["quality"]["ppl"] < b["quality"]["ppl_ceiling_exclusive"] and b["quality"]["ppl"] <= a["quality"]["ppl"],
            "quality target or baseline missed")
    outputs = {x["output_sha256"] for r in (base, candidate) for x in r["samples"]}
    require(len(outputs) == 1, "different generated text, review raw runs separately")
    return {"tail_sample_warning": a["repetitions"] < 20,
            "median_request_speedup": (base["summary"]["elapsed_ms"]["median"] /
                                      candidate["summary"]["elapsed_ms"]["median"]),
            "baseline_quantization": a["quantization"], "candidate_quantization": b["quantization"],
            "conditional_on": "operator-declared configuration, token IDs and quality evidence"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("manifest", type=Path)
    run_parser.add_argument("receipt", type=Path)
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("base", type=Path)
    compare_parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        result = compare(strict_json(args.base.read_bytes()), strict_json(args.candidate.read_bytes()))
    else:
        receipt = dict(schema=1, complete=False, start=utc())
        with args.receipt.open("x", encoding="utf-8") as file:
            def save():
                data = json.dumps(receipt, indent=2, allow_nan=False)
                file.seek(0)
                file.write(data + "\n")
                file.truncate()
                file.flush()

            try:
                run(strict_json(args.manifest.read_bytes()), receipt, save)
            except Exception as error:
                receipt.update(complete=False, failure=str(error), end=utc())
                save()
                raise
        result = receipt["summary"]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, HTTPException, subprocess.SubprocessError) as exc:
        sys.exit(f"benchmark failed: {exc}")
