"""Optional parity tests for the pinned PyTorch/Transformers reference stack."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from safetensors.torch import save_file
import quality_stream as qs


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

    @torch.inference_mode()
    def test_independent_windows_match_official_forward(self):
        tokens = torch.randint(0, 64, (1024,)).tolist()
        plan = list(qs.windows(1024, 512))
        qs.stream(self.model.config, self.weights, "cpu", tokens, plan, self.root)
        recorded = [[], []]
        for i, layer in enumerate(self.model.model.layers):
            layer.register_forward_hook(lambda m, x, y, i=i: recorded[i].append(y))
        logits = []
        for start in [0, 512]:
            ids = torch.tensor([tokens[start:start+511]])
            logits.append(self.model(ids, use_cache=False).logits[:, 256:])
        for name, tensors in [("layer-000", recorded[0]), ("layer-001", recorded[1]), ("logits", logits)]:
            expected = torch.cat(tensors, dim=1).float().cpu().contiguous().numpy().astype("<f4")
            self.assertTrue((self.root / (name + ".f32")).read_bytes() == expected.tobytes(), name)
        targets = struct.unpack("<510I", (self.root / "targets.u32").read_bytes())
        self.assertEqual(targets, tuple(range(257, 512)) + tuple(range(769, 1024)))

    def test_sparse_embedding(self):
        prefix = qs.PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        dense = self.model.model.layers[0].ple.ple_embedding.ngram_embedding.weight
        sparse = qs.SparseEmbedding(self.weights, prefix, 16, dense.shape)
        ids = torch.arange(len(dense)).flip(0).repeat(2, 1)
        self.assertTrue(torch.equal(sparse(ids), dense[ids]))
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


if __name__ == "__main__":
    unittest.main()
