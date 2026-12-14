"""Small CPU tests for the optional training-only imatrix writer."""
import io
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from quality_stream_test import tiny_config, save_shards, torch, qs
import quality_calibrate as cal


def read_entries(path):
    f = io.BytesIO(path.read_bytes())
    entries = {}
    for _ in range(struct.unpack("<I", f.read(4))[0]):
        size, = struct.unpack("<I", f.read(4))
        key = f.read(size).decode("ascii")
        count, width = struct.unpack("<II", f.read(8))
        sums = torch.tensor(struct.unpack(f"<{width}f", f.read(4 * width)))
        entries[key] = (count, sums)
    if f.read():
        raise AssertionError("trailing bytes")
    return entries


class CalibrationTest(unittest.TestCase):
    def test_synthetic_capture_publishes_last_and_checks_shards(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = tiny_config()
            cfg.save_pretrained(root)
            save_shards(root, qs.qwen.Qwen4MoeForCausalLM(cfg).eval().bfloat16())
            args = SimpleNamespace(device="cpu", cuda_budget_mib=None, checkpoint=root, output=root / "result",
                                   preprocessor=root / "dummy", archive=None)
            args.preprocessor.write_bytes(b"synthetic")
            pins = {k: qs.digest(root / k) for k in ("config.json", qs.INDEX)}
            shards = {p.name: qs.digest(p) for p in root.glob("*.safetensors")}
            with patch.object(qs, "PINS", pins), patch.object(qs, "SHARDS", shards), \
                    patch.object(qs.transformers.AutoTokenizer, "from_pretrained"), \
                    patch.object(cal, "train_ids", return_value=list(range(64)) * 64):
                cal.capture(args)
                manifest = json.loads((args.output / "calibration.json").read_text())
                self.assertEqual(manifest["inputs"], 4096)
                self.assertEqual(manifest["imatrix_sha256"], qs.digest(args.output / "imatrix.dat"))
                self.assertEqual(manifest["checkpoint_sha256"], {**pins, **shards})
                self.assertFalse((args.output / "imatrix.partial").exists())
                with self.assertRaisesRegex(ValueError, "new output"):
                    cal.capture(args)
                args.output = root / "bad"
                (root / "test-0.safetensors").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    cal.capture(args)
                self.assertFalse(args.output.exists())

    def test_refuse_non_training_member_or_bytes(self):
        for name in ("other", cal.MEMBER):
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(name, b"wrong")
            with self.assertRaises((KeyError, ValueError)):
                cal.train_ids(archive, b"", None)

    def test_invalid_moments(self):
        out = io.BytesIO()
        data = cal.Imatrix(out)
        for value in (float("inf"), float("nan"), -1, 1e100):
            with self.assertRaises(ValueError):
                data.add("bad", 1, torch.tensor([value], dtype=torch.float64))
        with self.assertRaises(ValueError):
            data.add("unobserved", 0, torch.ones(3))
        data.add("empty", 0, torch.zeros(3))
        with self.assertRaises(ValueError):
            data.add("empty", 1, torch.ones(3))

    def test_invalid_routes(self):
        routes = cal.Routed(tiny_config())
        for logits, weights, ids in [(float("nan"), 1., [0, 1]), (0., float("inf"), [0, 1]),
                                     (0., 1., [0., 1.])]:
            with self.assertRaises(ValueError):
                routes.record(None, [torch.ones(1, 32)], (torch.full((1, 4), logits),
                              torch.full((1, 2), weights), torch.tensor([ids])))
        for ids in ([0, 0], [1, 4], [-1, 2], [0]):
            with self.assertRaises(ValueError):
                routes.record(None, [torch.ones(1, 32)], (torch.zeros(1, 4), torch.ones(1, 2), torch.tensor([ids])))

    @torch.inference_mode()
    def test_matches_independent_full_forward(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cfg = tiny_config()
        cfg._attn_implementation = cfg._experts_implementation = "eager"
        model = qs.qwen.Qwen4MoeForCausalLM(cfg).eval().bfloat16()
        model.model.rotary_emb = qs.qwen.Qwen4MoeTextRotaryEmbedding(cfg)
        tokens = torch.randint(0, 64, (64,)).tolist()
        seen, choices, hidden = [], [], []
        layer = model.model.layers[0]
        layer.linear_attn.in_proj_qkv.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        layer.mlp.gate.register_forward_hook(lambda module, args, out: choices.append((args[0], out[2])))
        model.lm_head.register_forward_pre_hook(lambda module, args: hidden.append(args[0]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_shards(root, model)
            dest = root / "imatrix.dat"
            stats = cal.calibrate(cfg, qs.Weights(root), "cpu", tokens, 32, dest)
            entries = read_entries(dest)
        self.assertEqual(len(entries), stats["entries"])
        for total in stats["expert_counts"]:
            self.assertEqual(sum(total), len(tokens) * cfg.num_experts_per_tok)
        # Independently observe the actual F.linear calls on down-projection slices.
        linear = torch.nn.functional.linear
        slices = {w.data_ptr(): [] for w in layer.mlp.experts.down_proj}

        def capture(x, weight, *args, **kwargs):
            if weight.data_ptr() in slices:
                slices[weight.data_ptr()].append(x)
            return linear(x, weight, *args, **kwargs)

        with patch.object(torch.nn.functional, "linear", capture):
            for start in [0, 32]:
                model(torch.tensor([tokens[start:start+32]]), use_cache=False)
        prefix = qs.PREFIX + "layers.0."
        for key, xs in [(prefix + "linear_attn.in_proj_qkv.weight", seen), ("lm_head.weight", hidden)]:
            count, sums = entries[key]
            self.assertEqual(count, 64)
            self.assertTrue(torch.equal(sums, torch.cat(xs, dim=1).double().square().sum((0, 1)).float()))
        for e in range(cfg.num_experts):
            rows = torch.cat([x[(ids == e).any(dim=1)] for x, ids in choices])
            count, sums = entries[f"{prefix}mlp.experts.{e}.gate_up_proj"]
            self.assertEqual(count, len(rows))
            self.assertEqual(count, stats["expert_counts"][0][e])
            self.assertTrue(torch.equal(sums, rows.double().square().sum(dim=0).float()))
            n, down = entries[f"{prefix}mlp.experts.{e}.down_proj"]
            self.assertEqual(n, count)
            actual = slices[layer.mlp.experts.down_proj[e].data_ptr()]
            self.assertEqual(sum(map(len, actual)), count)
            expected = torch.zeros(cfg.moe_intermediate_size, dtype=torch.float64)
            for x in actual:
                expected += x.double().square().sum(0)
            self.assertTrue(torch.equal(down, expected.float()))


if __name__ == "__main__":
    unittest.main()
