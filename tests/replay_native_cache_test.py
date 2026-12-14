"""Deterministic LP64 serial-cache checks using the v2 sparse directory fixture."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_native_cache as sim
from replay_strace_test import fixture, GU, DN, LAYER

SIZES = (GU, DN)


class NativeTest(unittest.TestCase):
    def test_native_fixture(self):
        # tests/expert_cache.c, 16 KiB host. Exclude its forced concurrent
        # bypass (two reads) and stop before its injected down-read failure.
        alloc = sim.allocation(2572288 + 16383, LAYER, SIZES, 16384)
        self.assertEqual(alloc, dict(pairs=2, sets=1, reserved_bytes=2572288))
        layout = dict(slots=2, banks={1: alloc})
        row = sim.replay([0, 1, 0, 2, 0, 1], 6, 4, [(1, 0, 1, GU * 4)], SIZES, [], layout)
        self.assertEqual(row["cold"]["banks"][1],
                         dict(hits=2, misses=4, evictions=2, bypasses=0,
                              logical_bytes_saved=2 * (GU + DN)))
        self.assertEqual(row["cold"]["native"]["logical_reads"], 8)

    def test_limits(self):
        self.assertEqual(sim.allocation(GU + DN, LAYER, SIZES, 4096)["pairs"], 0)
        self.assertEqual(sim.allocation(1 << 30, GU * 3, SIZES, 4096)["pairs"], 3)
        # 99 slots fit in one metadata page. 100 need another 4096 bytes.
        limit = (GU + DN) * 100 + 4096
        self.assertEqual(sim.allocation(limit, limit, SIZES, 4096)["pairs"], 99)
        alloc = sim.allocation(limit + 4096, limit, SIZES, 4096)
        self.assertEqual(alloc, dict(pairs=100, sets=13, reserved_bytes=limit + 4096))
        with self.assertRaises(ValueError):
            sim.allocation(1 << 63, GU, SIZES, 4096)

    def test_uneven_conflicts_and_offset(self):
        # Nine slots split 5/4. Five even keys fit set 0, but shifting the
        # tensor by one projection moves all five into the smaller set 1.
        for start, expected in [(GU - 4096, 5), (GU, 0)]:
            layout = dict(slots=9, banks={1: dict(pairs=9, sets=2)})
            pair = (1, start, 1, start + GU * 10)
            r = sim.replay([0, 2, 4, 6, 8] * 2, 10, 10, [pair], SIZES, [], layout)
            self.assertEqual(r["cold"]["native"]["hits"], expected)
            self.assertEqual(r["repeat"]["native"]["hits"], expected * 2)
            self.assertEqual(r["cold"]["global_lru"]["hits"], 5)
            self.assertEqual(r["offline_cold_floor"]["hits"], 5)
            self.assertEqual(r["cold"]["banks"][1]["evictions"], 0 if expected else 6)

    def test_split_banks(self):
        banks = {0: DN * 4, 1: GU * 8, 2: DN * 4, 3: LAYER}
        # Last pair stands for an eligible MTP-only owner with no decode rows.
        pairs = [(1, 0, 0, 0), (1, GU * 4, 2, 0), (3, 0, 3, GU * 4)]
        plan = sim.plan(banks, pairs, SIZES, [0], 1024, 9, 2574, 4096)
        self.assertEqual(plan["resident_mib"], 2)
        self.assertEqual(plan["share_bytes"], 3 << 20)
        self.assertEqual(plan["slots"], 4)
        self.assertLessEqual(plan["reserved_bytes"], 6 << 20)
        r = sim.replay([0, 4, 1, 5, 2, 6] * 2, 6, 4, pairs, SIZES, [0], plan)
        self.assertEqual(r["cold"]["banks"][1]["bypasses"], 6)
        self.assertEqual(r["cold"]["banks"][1]["misses"], 6)
        self.assertEqual(r["cold"]["native"]["logical_reads"], 18)
        self.assertEqual(r["cold"]["global_lru"]["hits"], 3)
        self.assertEqual(r["offline_cold_floor"]["expert_bytes"], 9 * GU + 3 * DN)
        for free, cap in [(2568, 9), (9999, 2)]:
            layout = sim.plan(banks, pairs, SIZES, [0], 1024, cap, free, 4096)
            self.assertEqual(layout["slots"], 0)
            r = sim.replay([0, 4], 1, 4, pairs, SIZES, [0], layout)
            self.assertEqual(r["cold"]["native"], r["no_cache"])
            self.assertEqual(r["cold"]["banks"], {})
        for resident in [[0, 0], [999]]:
            with self.assertRaises(ValueError):
                sim.plan(banks, pairs, SIZES, resident, 100, 100, 5000, 4096)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, trace = Path(tmp) / "tiny.linfer", Path(tmp) / "routes.csv"
            fixture(model)
            banks, pairs, sizes, sha = sim.geometry(model, 2, 4)
            self.assertEqual(sizes, SIZES)
            self.assertEqual(banks[1], 2 * LAYER)
            self.assertEqual(pairs, [(1, 0, 1, GU * 4), (1, LAYER, 1, LAYER + GU * 4)])
            trace.write_text("token,layer,expert\n0,0,1\n0,1,1\n1,0,1\n1,1,1\n")
            command = [sys.executable, "-B", sim.__file__, str(model), str(trace),
                       "--layers", "2", "--experts", "4", "--top-k", "1",
                       "--origin", "synthetic", "--resident-bank", "0",
                       "--page-bytes", "16384", "--expert-cache-mib", "3",
                       "--preload-limit-mib", "4", "--available-mib", "4096"]
            r = json.loads(subprocess.check_output(command))
            self.assertEqual(r["model_header_directory_sha256"], sha)
            self.assertEqual(r["cold"]["native"]["hits"], 2)
            self.assertEqual(r["repeat"]["native"]["logical_reads"], 0)
            self.assertEqual(r["layout"]["banks"]["1"]["reserved_bytes"], 2572288)
            fixture(model, bad_shape=True)
            with self.assertRaises(ValueError):
                sim.geometry(model, 2, 4)


if __name__ == "__main__":
    unittest.main()
