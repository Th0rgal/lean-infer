"""Offline regression tests for the pinned llama.cpp reference setup."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import llama_reference as ref


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / "output"

    def fixture(self):
        # Restrict Git to local files. Force a legacy client default to exercise
        # the per-fetch override with a pin that is not an advertised ref.
        env = patch.dict(os.environ, {
            "PATH": os.environ["PATH"], "HOME": str(self.root),
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "protocol.version", "GIT_CONFIG_VALUE_0": "0",
            "GIT_AUTHOR_NAME": "test", "GIT_COMMITTER_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid", "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)
        repo = self.root / "fixture"
        self.clone = self.root / "local clone"
        self.patch = self.root / "fixture.patch"

        def git(*args):
            return subprocess.check_output(["git", "-C", repo, *args], encoding="utf-8").strip()

        repo.mkdir()
        git("init", "-q", "-b", "main")
        source = "tools/perplexity/perplexity.cpp"
        for name, text in {
            "src/llama-arch.cpp": '"qwen4exp"',
            "src/models/qwen4exp.cpp": "build_ple( build_moe_ffn( graph_mtp build_qsa",
            "common/speculative.cpp": '"draft-mtp"',
            "common/arg.cpp": '"--spec-draft-n-max"',
            source: "before",
        }.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text + "\n", encoding="utf-8")
        git("add", ".")
        tree = git("write-tree")
        self.pin = git("commit-tree", tree, "-m", "fixture")
        (repo / source).write_text("after\n", encoding="utf-8")
        git("add", ".")
        self.patch.write_text(git("diff", "--cached", self.pin) + "\n", encoding="utf-8")
        self.tree = git("write-tree")
        tip = git("commit-tree", self.tree, "-p", self.pin, "-m", "tip")
        git("update-ref", "refs/heads/main", tip)
        git("clone", "-q", repo, self.clone)
        pins = patch.dict(ref.PINS, {"upstream": (self.pin, tree), "tri-v2": (self.pin, self.tree)})
        sha = patch.object(ref, "PATCH_SHA", ref.digest(self.patch))
        for override in (pins, sha):
            override.start()
            self.addCleanup(override.stop)

    def invoke(self, variant, *args):
        with patch.object(sys, "argv", ["reference", variant, str(self.out), "--stage", "source", *args]):
            ref.main()

    def receipt(self):
        return json.loads((self.out / "reference.json").read_text(encoding="utf-8"))

    def test_non_tip_local_checkout_and_patch(self):
        self.fixture()
        self.invoke("tri-v2", "--local-repo", str(self.clone), "--patch", str(self.patch))
        result = self.receipt()
        self.assertTrue(result["complete"])
        self.assertEqual(result["revision"], self.pin)
        self.assertEqual(result["tree"], self.tree)
        self.assertEqual(result["local_repo"], str(self.clone))
        self.assertEqual(result["local_patch"], str(self.patch))
        self.assertNotIn("upstream", result)
        self.assertNotIn("patch_url", result)
        with self.assertRaises(FileExistsError):
            self.invoke("upstream", "--local-repo", str(self.clone))
        self.assertEqual(result, self.receipt())

    def test_bad_digest_stops_before_apply(self):
        self.fixture()
        self.patch.write_bytes(self.patch.read_bytes().replace(b"+after", b"+altered"))
        with patch.object(subprocess, "check_output", wraps=subprocess.check_output) as run:
            with self.assertRaisesRegex(ValueError, "patch: expected"):
                self.invoke("tri-v2", "--local-repo", str(self.clone), "--patch", str(self.patch))
            self.assertFalse(any("apply" in call.args[0] for call in run.call_args_list))
        self.assertFalse(self.receipt()["complete"])

    def test_wrong_tree(self):
        self.fixture()
        with patch.dict(ref.PINS, {"upstream": (self.pin, self.tree)}):
            with self.assertRaisesRegex(ValueError, "source tree: expected"):
                self.invoke("upstream", "--local-repo", str(self.clone))
        self.assertFalse(self.receipt()["complete"])

    def test_invalid_args(self):
        for args in (("--patch", "unused"), ("--cuda",)):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                self.invoke("upstream", *args)
            self.assertEqual(exc.exception.code, 2)
            self.assertFalse(self.out.exists())

    def test_compile_database(self):
        db = self.root / "compile_commands.json"
        (self.root / "batch.cxx").write_text('#include "qwen4exp.cpp"\n', encoding="utf-8")
        rows = [
            {"directory": str(self.root), "file": "batch.cxx", "command": "cc -o 'batch 7.o'"},
            {"directory": str(self.root), "file": "llama-mmap.cpp", "output": "map.o"},
            {"directory": str(self.root), "file": "ggml-backend.cpp", "output": "backend.o"},
        ]
        for model in ("batch.cxx", "qwen4exp.cpp"):
            rows[0]["file"] = model
            db.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(ref.object_targets(self.root), ["batch 7.o", "map.o", "backend.o"])
        db.write_text(json.dumps(rows[1:]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "compile targets for qwen4exp.cpp"):
            ref.object_targets(self.root)


if __name__ == "__main__":
    unittest.main()
