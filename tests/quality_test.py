"""Small deterministic tests for the independent PPL reader and trace protocol."""
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import quality as q
from quality_bf16 import check_ids


def write(path, kind, data):
    path.write_bytes(struct.pack(f"<{len(data)}{kind}", *data))


class Protocol(unittest.TestCase):
    def test_scored_positions(self):
        plan = list(q.windows(4096, 512))
        self.assertEqual(len(plan), 8)
        targets = q.positions(plan)
        self.assertEqual(len(targets), 2040)
        self.assertEqual(targets[:255], list(range(257, 512)))
        self.assertEqual(targets[255], 769)
        self.assertEqual(targets[-1], 4095)
        self.assertEqual(list(q.windows(4101, 512)), plan)
        self.assertEqual(q.positions(q.windows(65, 65)), list(range(33, 65)))

    def test_short_or_tiny_window(self):
        self.assertEqual(q.positions(q.windows(4, 512)), [1, 2, 3])
        self.assertEqual(list(q.windows(6, 3)), [(0, 0, 2), (2, 0, 2), (4, 0, 1)])
        self.assertEqual(q.positions(q.windows(6, 3)), [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            list(q.windows(1, 512))

    def test_tokenizer_prefix(self):
        check_ids([0, 1], [0, 1, 3])
        for actual in ([1, 0], [0]):
            with self.assertRaises(ValueError):
                check_ids([0, 1], actual)

    def test_stable_nll(self):
        self.assertAlmostEqual(q.nll([10001, 10000], 1)[0], math.log(1 + math.e))
        self.assertEqual(q.nll([-10001, -10001], 1), (math.log(2), 0))

    def test_one_based_rank_breaks_ties_by_token_id(self):
        row = [0, 3, 2, 3, 0]
        self.assertEqual([q.rank(row, i) for i in range(len(row))], [4, 1, 3, 2, 5])


class Differential(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.ref = base / "reference"
        self.cand = base / "candidate"
        self.log = base / "server.log"
        self.tokens = base / "tokens.u32"
        write(self.tokens, "I", [1, 0] * 64)
        self.targets = list(range(33, 64)) + list(range(97, 128))
        for root in (self.ref, self.cand):
            root.mkdir()
            (root / "complete").write_bytes(b"62\n")
            (root / "tokens.u32").write_bytes(self.tokens.read_bytes())
            write(root / "targets.u32", "I", self.targets)
            write(root / "logits.f32", "f", [0, 0] * 62)
            write(root / "layer-000.f32", "f", [3, 4] * 126)
        self.log.write_text("[evalPerplexity] [1/2] scored=31 ppl=2.000000\n"
                            "[evalPerplexity] [2/2] scored=62 ppl=2.000000\n"
                            "[linfer-serve] PPL=2.000000 tokens=128 window=64 elapsed_ms=37\n")
        self.args = Namespace(tokens=self.tokens, reference=self.ref, candidate=self.cand,
                              layers=1, layer_width=2, log=self.log, vocab=2, window=64)

    def test_cli(self):
        result = subprocess.check_output([
            sys.executable, q.__file__, self.tokens, self.ref, "--candidate", self.cand,
            "--log", self.log, "--window", "64", "--vocab", "2",
            "--layer-width", "2", "--layers", "1"])
        r = json.loads(result)
        self.assertEqual(r["reference"]["ppl"], 2)
        self.assertEqual(r["top1_agreement"], 1)
        self.assertEqual(r["candidate"]["logit_rmse"], 0)
        self.assertEqual(r["log_vs_reference"]["cumulative_ppl_delta"], [0, 0])
        self.assertEqual(r["layers"][0]["min_cosine"], 1)
        self.assertEqual(len(r["reference"]["sha256"]), 4)

    def test_perturbation(self):
        write(self.cand / "logits.f32", "f", [0, 0] * 31 + [0, 10] + [0, 0] * 30)
        write(self.cand / "layer-000.f32", "f", [3, 4] * 63 + [4, -3] + [3, 4] * 62)
        r = q.evaluate(self.args)
        self.assertEqual(r["worst_target"], 97)
        self.assertEqual(r["candidate"]["max_abs_logit_error"], 10)
        self.assertAlmostEqual(r["top1_agreement"], 61 / 62)
        self.assertEqual(r["layers"][0]["worst_input"], 64)
        self.assertEqual(r["layers"][0]["below_0_9995"], 1)
        self.assertGreater(r["candidate"]["ppl"], 2)
        self.assertAlmostEqual(r["candidate"]["ppl"], math.exp(
            (61 * math.log(2) + math.log(1 + math.exp(10))) / 62))

    def test_native_disagreement_and_scored_id_alignment(self):
        ids = q.read_tokens(self.tokens, 2)
        plan = list(q.windows(len(ids), 64))
        write(self.cand / "logits.f32", "f", [0, 0] * 31 + [0, 1] + [0, 0] * 30)
        ref, cand = q.scores([self.ref, self.cand], ids, plan, 2, ranks=True)
        losses = [math.log(2)] * 62
        losses[31] = math.log1p(math.e)
        scored = [ids[pos] for pos in self.targets]
        write(self.cand / "nll.f64", "d", losses)
        write(self.cand / "scored_ids.u32", "I", scored)
        result = q.compare_native(self.cand, ids, plan, ref, cand)
        self.assertEqual(result["target_positions"], self.targets)
        self.assertEqual(result["target_ids"], scored)
        self.assertEqual(result["first_target_rank_disagreement"], 97)
        self.assertEqual(result["target_rank_disagreements"], 1)
        self.assertEqual(result["first_top1_disagreement"], 97)
        self.assertEqual(cand["target_rank"][31], 2)
        self.assertLess(cand["native_max_abs_nll_error"], 1e-12)
        self.assertIn("nll.f64", cand["sha256"])
        self.assertIn("scored_ids.u32", cand["sha256"])
        # A row permutation can preserve total NLL while corrupting target alignment.
        for value in (float("nan"), float("inf"), -1, losses[0], losses[31] + 1e-8):
            write(self.cand / "nll.f64", "d", losses[:31] + [value, losses[31]] + losses[33:])
            with self.assertRaisesRegex(ValueError, "target 97 ID 0: native NLL"):
                q.compare_native(self.cand, ids, plan, ref, cand)
        write(self.cand / "nll.f64", "d", losses)
        write(self.cand / "scored_ids.u32", "I", scored[:31] + [1] + scored[32:])
        with self.assertRaisesRegex(ValueError, "target 97: native scored ID 1"):
            q.compare_native(self.cand, ids, plan, ref, cand)
        for name in ("nll.f64", "scored_ids.u32"):
            path = self.cand / name
            data = path.read_bytes()
            for corrupted in (data[:-1], data + b"x"):
                path.write_bytes(corrupted)
                with self.assertRaisesRegex(ValueError, "expected 62 values"):
                    q.compare_native(self.cand, ids, plan, ref, cand)
            path.write_bytes(data)

    def test_native_requires_pinned_inputs(self):
        self.args.native_scores = True
        with self.assertRaisesRegex(ValueError, "eight 512-token"):
            q.evaluate(self.args)
        self.args.window, self.args.vocab = 512, 248320
        write(self.tokens, "I", [1, 0] * 2048)
        with self.assertRaisesRegex(ValueError, "unexpected WikiText-2 token prefix"):
            q.evaluate(self.args)

    def test_position_error_locates_first_shift_after_reset(self):
        wrong = self.targets[:31] + [v - 1 for v in self.targets[31:]]
        write(self.cand / "targets.u32", "I", wrong)
        with self.assertRaisesRegex(ValueError, "targets.u32: row 31 has 96, expected 97"):
            q.evaluate(self.args)

    def test_nonfinite_truncated_or_misaligned(self):
        for name, kind, values in [
                ("logits.f32", "f", [0, float("nan")] * 62),
                ("logits.f32", "f", [0] * 123),
                ("logits.f32", "f", [0] * 125),
                ("tokens.u32", "I", [0, 1] * 64),
                ("targets.u32", "I", [v - 1 for v in self.targets]),
                ("layer-000.f32", "f", [0, float("inf")] * 126),
                ("layer-000.f32", "f", [0, 0] * 126)]:
            path = self.cand / name
            write(path, kind, values)
            with self.subTest(name=name), self.assertRaises(ValueError):
                q.evaluate(self.args)
            path.write_bytes((self.ref / name).read_bytes())
        (self.cand / "layer-000.f32").unlink()
        with self.assertRaises(ValueError):
            q.evaluate(self.args)

    def test_complete_and_logits_only(self):
        (self.ref / "layer-000.f32").unlink()
        self.args.layers = 0
        self.assertEqual(q.evaluate(self.args)["layers_checked"], 0)
        (self.cand / "complete").write_bytes(b"61\n")
        with self.assertRaises(ValueError):
            q.evaluate(self.args)

    def test_log_rejection(self):
        log = self.log.read_text()
        for bad in (log.replace("62", "63"), log.replace("128", "129"),
                    log.replace("64", "32"), log + log, ""):
            self.log.write_text(bad)
            with self.assertRaises(ValueError):
                q.evaluate(self.args)

    def test_mismatch_is_reported(self):
        self.log.write_text(self.log.read_text().replace("2.000000", "3.000000"))
        self.assertEqual(q.evaluate(self.args)["log_vs_reference"]["final_ppl_delta"], 1)


if __name__ == "__main__":
    unittest.main()
