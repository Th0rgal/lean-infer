"""Optional parity tests for the pinned PyTorch/Transformers reference stack."""
import csv
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from safetensors.torch import load_file, save_file
import quality_stream as qs
from replay_experts import load_routes


def tiny_config():
    return qs.qwen.Qwen4MoeTextConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=16, linear_num_key_heads=1, linear_value_head_dim=16,
        linear_num_value_heads=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_experts_per_tok=2, num_experts=4, layer_types=["linear_attention", "full_attention"],
        pad_token_id=None, bos_token_id=1, eos_token_id=1, hc_count=4, hc_lowrank=8,
        ple_layer_ids=[1], ple_embed_dim=16, heads_per_ngram=2, ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=16, split_ngram_parts=16, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=64,
        rope_parameters=dict(rope_type="default", mrope_interleaved=True, mrope_section=[1, 1, 0],
                             partial_rotary_factor=0.25, rope_theta=10000000))


def save_shards(root, model):
    tensors = [{}, {}]
    for name, value in model.state_dict().items():
        key = name.replace("model.", qs.PREFIX, 1)
        if key.endswith("ngram_embedding.weight"):
            for i, rows in enumerate(value.chunk(model.config.split_ngram_parts)):
                tensors[i % 2][f"{key[:-6]}shard_{i}.weight"] = rows.clone()
        else:
            tensors[0][key] = value
    index = {}
    for i, shard in enumerate(tensors):
        name = f"test-{i}.safetensors"
        save_file(shard, root / name)
        index.update(dict.fromkeys(shard, name))
    (root / qs.INDEX).write_text(json.dumps(dict(metadata={}, weight_map=index)))


class StreamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = tiny_config()
        model = qs.qwen.Qwen4MoeForCausalLM(config).eval().bfloat16()
        save_shards(self.root, model)
        config.save_pretrained(self.root)
        # Compare with the official concatenating loader, including its nonpersistent RoPE buffers.
        self.model, info = qs.qwen.Qwen4MoeForCausalLM.from_pretrained(
            self.root, config=config, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="eager", experts_implementation="eager", output_loading_info=True)
        self.assertFalse(any(info.values()), info)
        self.weights = qs.Weights(self.root)

    def test_float32_source_outside_pinned_schema(self):
        key = qs.PREFIX + "layers.0.linear_attn.A_log"
        shard = self.weights.files[key]
        tensors = load_file(shard)
        value = tensors[key].float() + 0.000123
        tensors[key] = value
        replacement = self.root / "replacement.safetensors"
        save_file(tensors, replacement)
        replacement.replace(shard)
        # 5.27.1 has no Qwen4 BF16 exceptions. Its generic loader rounds this
        # modified shard, but the frozen protocol must reject a different source.
        official = qs.qwen.Qwen4MoeForCausalLM.from_pretrained(
            self.root, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="eager", experts_implementation="eager")
        self.assertEqual(official._get_dtype_plan(torch.bfloat16), {})
        actual = official.model.layers[0].linear_attn.A_log
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(actual, value.bfloat16()))
        self.assertFalse(torch.equal(actual.float(), value))
        with self.assertRaisesRegex(ValueError, "A_log: wrong tensor shape or dtype"):
            qs.decoder(self.model.config, self.weights, "cpu", 0)

    @torch.inference_mode()
    def test_independent_windows_match_official_forward(self):
        tokens = torch.randint(0, 64, (1024,)).tolist()
        plan = list(qs.windows(1024, 512))
        qs.stream(self.model.config, self.weights, "cpu", tokens, plan, self.root, routes=True)
        recorded = [[], []]
        routes = [[], []]
        for i, layer in enumerate(self.model.model.layers):
            layer.mlp.gate.register_forward_hook(lambda m, x, y, i=i: routes[i].append(y[2]))
            layer.register_forward_hook(lambda m, x, y, i=i: recorded[i].append(y))
        logits = []
        for start in [0, 512]:
            ids = torch.tensor([tokens[start:start+511]])
            logits.append(self.model(ids, use_cache=False).logits[:, 256:])
        for name, tensors in [("layer-000", recorded[0]), ("layer-001", recorded[1]), ("logits", logits)]:
            expected = torch.cat(tensors, dim=1).float().cpu().contiguous().numpy().astype("<f4")
            self.assertTrue((self.root / (name + ".f32")).read_bytes() == expected.tobytes(), name)
        with (self.root / "routes.csv").open() as f:
            observed = [tuple(map(int, row.values())) for row in csv.DictReader(f)]
        self.assertEqual(observed, [(window * 511 + pos, layer, int(routes[layer][window][pos, rank]),
                                     window, pos, rank)
                                    for window in range(2) for pos in range(511)
                                    for layer in range(2) for rank in range(2)])
        requests = load_routes(self.root / "routes.csv", 2, 4, 2)
        self.assertEqual(list(requests), [4 * r[1] + r[2] for r in observed])
        targets = struct.unpack("<510I", (self.root / "targets.u32").read_bytes())
        self.assertEqual(targets, tuple(range(257, 512)) + tuple(range(769, 1024)))

    def test_invalid_routes(self):
        plan = [(0, 0, 1)]
        cfg = SimpleNamespace(num_hidden_layers=1, num_experts=4, num_experts_per_tok=2)
        for data in ([], [torch.tensor([[0]])], [torch.tensor([[1, 1]])],
                     [torch.tensor([[2, 4]])], [torch.tensor([[1., 2.]])]):
            with tempfile.TemporaryDirectory() as out, self.assertRaises(ValueError):
                qs.write_routes(Path(out), data, cfg, plan)

    def test_sparse_embedding(self):
        prefix = qs.PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        dense = self.model.model.layers[0].ple.ple_embedding.ngram_embedding.weight
        sparse = qs.SparseEmbedding(self.weights, prefix, 16, dense.shape)
        ids = torch.arange(len(dense)).flip(0).repeat(2, 1)
        self.assertTrue(torch.equal(sparse(ids), dense[ids]))
        # Exercise both transfer boundaries without requiring GPU access.
        remote = Mock(device=torch.device("meta"), shape=ids.shape)
        remote.to.return_value = ids
        gathered = sparse(remote)
        remote.to.assert_called_once_with("cpu")
        self.assertEqual(gathered.device, remote.device)
        self.assertEqual(gathered.shape, (*ids.shape, dense.shape[1]))
        with self.assertRaisesRegex(ValueError, "index outside"):
            sparse(torch.tensor([-1]))
        with self.assertRaisesRegex(ValueError, "index outside"):
            sparse(torch.tensor([len(dense)]))
        with self.assertRaisesRegex(ValueError, "row count"):
            qs.SparseEmbedding(self.weights, prefix, 15, dense.shape)

    def test_refuse_wrong_head(self):
        with torch.device("meta"):
            head = torch.nn.Linear(32, 63, bias=False)
        with self.assertRaisesRegex(ValueError, "shape or dtype"):
            self.weights.assign(head, "lm_head.", "cpu")

    def test_refuse_meta_buffer(self):
        with torch.device("meta"):
            head = torch.nn.Linear(32, 64, bias=False)
            head.register_buffer("scratch", torch.empty(1), persistent=False)
        with self.assertRaisesRegex(ValueError, "uninitialized meta buffer"):
            self.weights.assign(head, "lm_head.", "cpu")


class PreflightTest(unittest.TestCase):
    def test_reject_invalid_budget_at_cli(self):
        for device, budget in [("cpu", 1), ("cuda:0", -1), ("cuda:0", 0), ("cuda:0", None)]:
            argv = ["stream", "checkpoint", "text", "tokens", "out", "--device", device]
            if budget is not None:
                argv.extend(["--cuda-budget-mib", str(budget)])
            with self.subTest(argv=argv), patch.object(sys, "argv", argv), patch("sys.stderr"), \
                    patch.object(qs, "capture") as capture:
                with self.assertRaises(SystemExit) as exc:
                    qs.main()
                self.assertEqual(exc.exception.code, 2)
                capture.assert_not_called()

    def test_invalid_cuda_before_hash(self):
        with tempfile.TemporaryDirectory() as root, patch.object(qs, "digest") as digest, \
                patch.object(torch, "cuda") as cuda:
            args = SimpleNamespace(device="cuda:0", cuda_budget_mib=2, output=Path(root) / "out")
            cuda.device_count.return_value = 1
            for available, free_mib, bf16 in [(False, 3, True), (True, 1, True), (True, 3, False)]:
                cuda.is_available.return_value = available
                cuda.mem_get_info.return_value = (free_mib * 2**20, 4 * 2**20)
                cuda.is_bf16_supported.return_value = bf16
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    qs.capture(args)
            digest.assert_not_called()
            cuda.set_per_process_memory_fraction.assert_not_called()
            cuda.is_bf16_supported.return_value = True
            qs.prepare_device(args.device, args.cuda_budget_mib)
            cuda.set_per_process_memory_fraction.assert_called_once_with(0.5, torch.device("cuda:0"))

    def test_invalid_destination_before_hash(self):
        with tempfile.TemporaryDirectory() as root, patch.object(qs, "digest") as digest:
            path = Path(root) / "link"
            path.symlink_to(Path(root) / "missing")
            for out in (Path(root), path, Path(root) / "missing" / "out"):
                with self.assertRaisesRegex(ValueError, "output directory"):
                    qs.capture(SimpleNamespace(output=out))
            digest.assert_not_called()


if __name__ == "__main__":
    unittest.main()
