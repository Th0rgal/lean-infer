"""Small loopback HTTP fixtures. Run from repository root with python3 -B tests/bench_http.py."""
import copy
import errno
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench


def response(engine):
    result = {"usage": {"prompt_tokens": 128, "completion_tokens": 129, "total_tokens": 257},
              "choices": [{"message": {"content": "sentence"}, "finish_reason": "stop"}],
              "model": "qwen4-35b-a3b-linfer"}
    if engine == "linfer":
        result["linfer_telemetry"] = dict(prefill_ms=80, decode_ms=256100, mtp_steps=128,
                                           mtp_accepted=0, decode_tok_s=0.4)
    else:
        result["timings"] = dict(prompt_ms=80, predicted_ms=256100, prompt_n=128, predicted_n=129)
    return result


class Handler(BaseHTTPRequestHandler):
    def send(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        assert self.path == "/health"
        if not hasattr(self.server, "polled"):
            self.server.polled = True
            self.send_error(503)
            return
        self.send(dict(status="ok", model_ready="loopback" not in sys.argv, tokenizer_ready=True,
                       prefix_cache_entries=0, cdsp_ready=False))

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["max_tokens"] in (129, 130) and not payload["stream"]
        assert not payload["cache_prompt"] and payload["temperature"] == 0
        if self.path == "/v1/completions":
            assert "--no-op-offload" in sys.argv and "--no-warmup" in sys.argv
            assert sys.argv[sys.argv.index("--ubatch-size")+1] == "64"
            assert payload["prompt"] == [248045] + list(range(125)) + [248068, 248069]
            assert "messages" not in payload
            data = response("llama.cpp")
            data["choices"] = [{"text": "sentence", "finish_reason": "length"}]
            data["timings"]["cache_n"] = 0
            self.send(data)
            return
        assert self.path == "/v1/chat/completions"
        assert payload["messages"][0]["content"] == "Test ā"
        data = response("linfer" if "--mtp-width" in sys.argv else "llama.cpp")
        if "--spec-draft-n-max" in sys.argv:
            data["timings"].update(draft_n=370, draft_n_accepted=0)
        if "--mtp-width" in sys.argv and sys.argv[sys.argv.index("--mtp-width")+1] == "4":
            data["linfer_telemetry"].update(mtp_drafted=381)
        self.send(data)


def manifest(engine):
    return dict(engine=engine, revision="a"*40, hardware="mock", quantization="test",
                checkpoint_sha256="b"*64, tokenizer_sha256=bench.digest(__file__),
                engram_source_sha256="c"*64,
                artifacts=dict(model=__file__, tokenizer=__file__, engram=__file__),
                binary=sys.executable, prompt="sample", args=[], model_id="qwen4-35b-a3b-linfer",
                prompt_ids_sha256="c"*64, build_flags="-O3", width=1, timeout_s=5,
                cpus=[min(os.sched_getaffinity(0))], budget_mib=1024, residency="CPU",
                track="synthetic", context=512, pp=128, tg=128, warmups=1, repetitions=3,
                quality=dict(ppl_ceiling_exclusive=5.25, ppl=5.1, protocol_sha256="d"*64, receipt_sha256="e"*64))


class Bench(unittest.TestCase):
    def setUp(self):
        try:
            bench.artifact_digest(__file__)
        except OSError as exc:
            if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP):
                self.skipTest("repository filesystem lacks O_DIRECT")
            raise

    def test_artifact_digest(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"x" * (4 << 20) + b"tail")
            f.flush()
            try:
                self.assertEqual(bench.artifact_digest(f.name), bench.digest(f.name))
            except OSError as exc:
                if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP):
                    self.skipTest("temporary directory lacks O_DIRECT")
                raise

    def test_usage(self):
        cfg = manifest("linfer")
        cfg["width"] = 4
        data = response("linfer")
        data["usage"]["prompt_tokens_details"] = None
        data["linfer_telemetry"].update(mtp_steps=64, mtp_accepted=65)
        self.assertEqual(bench.parse(cfg, data)["mtp_accepted"], 65)
        for details in ({"cached_tokens": 1}, [], {"cached_tokens": False}):
            data["usage"]["prompt_tokens_details"] = details
            with self.assertRaises(ValueError):
                bench.parse(cfg, data)
        data["usage"]["prompt_tokens_details"] = None
        data["choices"][0]["message"]["reasoning_content"] = "hidden"
        with self.assertRaises(ValueError):
            bench.parse(cfg, data)

    def collect(self, engine, expected=0, **overrides):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            # Direct argv execution, as for the real server.
            server = directory / "fixture"
            server.write_text(f"#!/bin/sh\nexec '{sys.executable}' -B '{__file__}' --fixture \"$@\"\n")
            server.chmod(0o700)
            prompt = directory / "prompt"
            prompt.write_text("Test ā")
            cfg = manifest(engine)
            cfg.update(prompt=str(prompt), binary=str(server), **overrides)
            spec = directory / "config.json"
            spec.write_text(json.dumps(cfg))
            outfile = directory / "receipt.json"
            result = subprocess.run([sys.executable, "-B", ROOT / "scripts/bench.py", "run",
                                     spec, outfile], capture_output=True, timeout=15)
            self.assertEqual(result.returncode, expected, result.stderr)
            return json.loads(outfile.read_text())

    def test_servers(self):
        a = self.collect("llama.cpp")
        b = self.collect("linfer")
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / name for name in ("a", "b")]
            for path, obj in zip(paths, (a, b)):
                path.write_text(json.dumps(obj))
            out = subprocess.check_output([sys.executable, "-B", ROOT / "scripts/bench.py",
                                           "compare", *paths])
            self.assertEqual(json.loads(out), bench.compare(a, b))
        self.assertGreater(bench.compare(a, b)["median_request_speedup"], 0)
        self.assertEqual(b["summary"]["decode_tok_s"]["median"], 128000/256100)
        self.assertEqual(b["summary"]["prefill_tok_s"]["median"], 1600)
        self.assertEqual(len(b["warmups"]), 1)
        self.assertEqual(len(b["servers"]), 1)
        self.assertEqual(len(b["samples"]), 3)
        for key in ("width", "pp", "tg", "budget_mib", "track", "prompt_ids_sha256",
                    "checkpoint_sha256", "tokenizer_sha256", "residency", "hardware"):
            mutated = copy.deepcopy(b)
            mutated["config"][key] = {"width": 2, "pp": 127, "tg": 127, "budget_mib": 512,
                                      "track": "simulation", "hardware": "other",
                                      "residency": "other"}.get(key, "f"*64)
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.compare(a, mutated)
        for mutate in (lambda r: r.update(complete=False), lambda r: r["samples"].pop(),
                       lambda r: r["servers"][0]["health"].update(cdsp_ready=True),
                       lambda r: r["servers"][0].update(affinity=[]),
                       lambda r: r["samples"][0].update(output_sha256=""),
                       lambda r: r["samples"][0].update(decode_ms=None),
                       lambda r: r.update(binary_sha256=""),
                       lambda r: r.update(schema=True),
                       lambda r: r["samples"][0].update(mtp_accepted=1),
                       lambda r: r["servers"][0]["command"].append("--alias"),
                       lambda r: r["samples"][0].update(output_sha256="f"*64),
                       lambda r: r["config"].pop("quality"),
                       lambda r: r["config"]["quality"].update(protocol_sha256="0"*64),
                       lambda r: r["config"]["quality"].update(ppl=5.25),
                       lambda r: r["config"]["quality"].update(ppl=5.2)):
            mutated = copy.deepcopy(b)
            mutate(mutated)
            with self.assertRaises(ValueError):
                bench.compare(a, mutated)

    def test_restart(self):
        r = self.collect("linfer", warmups=0, repetitions=2)
        self.assertEqual(len(r["servers"]), 2)
        self.assertEqual(len(r["warmups"]), 0)

    def test_failures_preserved(self):
        for overrides in (dict(args=["loopback"]), dict(tg=129), dict(pp=126), dict(width=0),
                          dict(context=250), dict(args=["--host=127.0.0.1"])):
            with self.subTest(overrides=overrides):
                r = self.collect("linfer", expected=1, **overrides)
                self.assertFalse(r["complete"])
                self.assertIn("failure", r)
                if overrides.get("tg") == 129:
                    self.assertIn("early stop or truncated output", r["failure"])

    def test_nonfinite_json(self):
        for x in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.assertRaises(ValueError):
                bench.strict_json('{"field":' + x + '}')
        receipt = self.collect("linfer", expected=1, timeout_s=float("nan"))
        self.assertFalse(receipt["complete"])
        self.assertIn("failure", receipt)

    def test_verified_surplus_is_not_delivered(self):
        cfg = manifest("linfer")
        cfg["width"] = 4
        data = response("linfer")
        data["linfer_telemetry"].update(mtp_steps=64, mtp_accepted=65)
        sample = bench.parse(cfg, data)
        sample["elapsed_ms"] = 300000
        report = bench.summary(dict(config=cfg, samples=[sample] * 3))
        self.assertEqual(report["decode_tok_s"]["median"], 128000/256100)
        data["usage"].update(completion_tokens=130, total_tokens=258)
        with self.assertRaisesRegex(ValueError, "early stop or truncated"):
            bench.parse(cfg, data)

    def test_explicit_mtp(self):
        cfg = manifest("llama.cpp")
        cfg["width"] = 4
        with self.assertRaises(ValueError):
            bench.validate(cfg)
        cfg["mtp_args"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
        bench.validate(cfg)
        self.assertEqual(bench.command(cfg, 8080)[-4:], cfg["mtp_args"])

    def test_matched_drafts(self):
        opts = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
        a = self.collect("llama.cpp", width=4, mtp_args=opts)
        b = self.collect("linfer", width=4)
        self.assertEqual(a["samples"][0]["draft_n"], 370)
        self.assertEqual(b["samples"][0]["mtp_drafted"], 381)
        self.assertGreater(bench.compare(a, b)["median_request_speedup"], 0)
        for r, k in ((a, "draft_n"), (b, "mtp_drafted")):
            for value in (None, 0, False, -1):
                bad = copy.deepcopy(r)
                bad["samples"][0][k] = value
                with self.subTest(key=k, value=value), self.assertRaises(ValueError):
                    bench.compare(bad, bad)
            bad = copy.deepcopy(r)
            del bad["warmups"][0][k]
            bad["warmups"][0].pop("draft_n_accepted", None)
            with self.assertRaisesRegex(ValueError, "missing .* draft evidence"):
                bench.compare(bad, bad)
        for opts in (["--draft", "3"], ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]):
            with self.assertRaises(ValueError):
                bench.verify_reference_options(dict(a["config"], mtp_args=opts))
        for opt in ("--spec-type", "--spec_synth_len", "--spec-synth-rates=1"):
            with self.assertRaises(ValueError):
                bench.verify_reference_options(dict(a["config"], args=[opt]))

    def test_invalid_drafts(self):
        for extra in (dict(draft_n=1), dict(draft_n_accepted=1),
                      dict(draft_n=2, draft_n_accepted=3), dict(draft_n=True, draft_n_accepted=1)):
            data = response("llama.cpp")
            data["timings"].update(extra)
            with self.assertRaises(ValueError):
                bench.parse(dict(manifest("llama.cpp"), width=4), data)
        data = response("llama.cpp")
        data["timings"].update(draft_n=1, draft_n_accepted=1)
        with self.assertRaisesRegex(ValueError, "unexpected speculation"):
            bench.parse(manifest("llama.cpp"), data)
        data = response("linfer")
        for attempted in (1, 382):
            data["linfer_telemetry"].update(mtp_drafted=attempted)
            with self.assertRaisesRegex(ValueError, "drafts inconsistent"):
                bench.parse(dict(manifest("linfer"), width=4), data)

    def test_bad_timing(self):
        cfg = manifest("llama.cpp")
        result = response("llama.cpp")
        del result["timings"]
        self.assertIsNone(bench.parse(cfg, result)["decode_ms"])
        for name, value in [("prompt_n", 1), ("predicted_n", 128), ("cache_n", 1),
                            ("predicted_ms", 0), ("predicted_ms", float("inf"))]:
            data = response("llama.cpp")
            data["timings"][name] = value
            with self.assertRaises(ValueError):
                bench.parse(cfg, data)
        cfg = manifest("linfer")
        for name, value in [("mtp_accepted", 1), ("mtp_steps", 3), ("decode_ms", 0)]:
            data = response("linfer")
            data["linfer_telemetry"][name] = value
            with self.assertRaises(ValueError):
                bench.parse(cfg, data)


if __name__ == "__main__":
    if "--fixture" in sys.argv:
        HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port")+1])), Handler).serve_forever()
    else:
        unittest.main()
