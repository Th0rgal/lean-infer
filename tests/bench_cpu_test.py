"""One loopback process at a time. No production model or server required."""
import copy
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench_http
import bench
import bench_cpu as cpu


class Paired(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lean = self.root / "mocklean"
        self.lean.write_text(f"""#!{sys.executable}
import json, struct, sys
from pathlib import Path
body = json.loads(Path(sys.argv[-2]).read_bytes())
assert body["messages"] == [dict(role="user", content="Test ā")]
assert body["enable_thinking"] is False
ids = [248045] + list(range(125)) + [248068, 248069]
Path(sys.argv[-1]).write_bytes(struct.pack("<128I", *ids))
""", encoding="utf-8")
        self.lean.chmod(0o700)
        lib = self.root / "LeanInfer/Host"
        lib.mkdir(parents=True)
        (lib / "Tokenizer.olean").write_bytes(b"fixture")
        self.cfg = bench_http.manifest("linfer")
        prompt = self.root / "prompt"
        prompt.write_text("Test ā", encoding="utf-8")
        self.cfg.pop("prompt_ids_sha256")
        server = self.root / "cmake/bin/llama-server"
        server.parent.mkdir(parents=True)
        server.write_text(f"#!/bin/sh\nexec '{sys.executable}' -B '{bench_http.__file__}' --fixture \"$@\"\n")
        server.chmod(0o700)
        arch = "arm64" if platform.machine() == "aarch64" else "x86_64"
        self.cfg.update(binary=str(server), prompt=str(prompt), track=arch+"-cpu", warmups=0, repetitions=1)
        revision, tree = cpu.reference.PINS["upstream"]
        self.build = dict(stage="tools", complete=True, source_verified=True, variant="upstream",
                          revision=revision, tree=tree, binary_sha256={"llama-server": bench.digest(server)},
                          configure=["-DGGML_"+k+"=OFF" for k in ("CUDA", "METAL", "VULKAN", "HEXAGON")])
        self.receipt = self.root / "reference.json"
        self.receipt.write_text(json.dumps(self.build))
        for i in (1, 2):
            (self.root / f"model-{i:05}-of-00002.gguf").write_bytes(bytes([i]))
        self.ref = {k: self.cfg[k] for k in cpu.SOURCES}
        self.ref.update(reference=str(self.receipt), quantization="fixture",
                        model=str(self.root / "model-00001-of-00002.gguf"))

    def test_pair(self):
        out = self.root / "new"
        summary = cpu.run(self.cfg, self.ref, out, "llama.cpp", self.lean, self.root)
        pair = json.loads((out / "pair.json").read_bytes())
        self.assertTrue(pair["complete"] and pair["same_output_text"])
        a, b = pair["runs"].values()
        self.assertEqual(a["endpoint"], "/v1/completions")
        self.assertEqual(b["endpoint"], "/v1/chat/completions")
        self.assertEqual(a["config"]["prompt_ids_sha256"], b["config"]["prompt_ids_sha256"])
        self.assertEqual(a["artifacts"]["shard2"], bench.sha(bytes([2])))
        self.assertNotIn("quality", a["config"])
        self.assertNotIn("elapsed_ms", summary["llama.cpp"])
        with self.assertRaisesRegex(ValueError, "incompatible receipt"):
            bench.compare(a, b)

    def test_expert_paging_options(self):
        opts = ["--preload-limit-mib", "3072", "--expert-cache-mib", "1024"]
        flag = "--page-expert-banks"
        for args in ([flag, *opts], [*opts, flag], ["--paged-moe", *opts], opts):
            cpu.prepare(dict(self.cfg, args=args), self.ref)
        for args in ([flag], [flag, "--paged-moe", *opts], [flag, *opts, flag], [flag+"=1", *opts]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cpu.prepare(dict(self.cfg, args=args), self.ref)

    def test_reference_pin(self):
        for mutation in (dict(stage="objects"), dict(tree="f"*40), dict(complete=False),
                         dict(source_verified=False), dict(configure=["-DGGML_CUDA=ON"]),
                         dict(binary_sha256={"llama-server": "a"*64})):
            self.receipt.write_text(json.dumps(dict(self.build, **mutation)))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                cpu.prepare(self.cfg, self.ref)

    def test_confounds(self):
        for change in (dict(args=["--cdsp"]), dict(width=2), dict(engram_source_sha256="b"*64)):
            with self.assertRaises(ValueError):
                cpu.prepare(dict(self.cfg, **change), self.ref)
        with patch.dict(os.environ, {"LINFER_CUDA_MIB": "1"}), self.assertRaises(ValueError):
            cpu.prepare(self.cfg, self.ref)
        with self.assertRaisesRegex(ValueError, "rendered 128"):
            cpu.run(dict(self.cfg, pp=129), self.ref, self.root / "bad", "linfer", self.lean, self.root)
        self.assertFalse((self.root / "bad").exists())

    def test_extra_bos_or_cached_prompt(self):
        base = bench_http.response("llama.cpp")
        base["choices"] = [dict(text="sentence", finish_reason="length")]
        for fields in (dict(cache_n=0, prompt_n=129), dict(cache_n=1), {}):
            data = copy.deepcopy(base)
            data["timings"].update(fields)
            with self.assertRaises(ValueError):
                bench.parse(bench_http.manifest("llama.cpp"), data, text_completion=True)


if __name__ == "__main__":
    unittest.main()
