"""Small independent oracles for the scalar route simulator."""
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import replay_experts as sim


def exhaustive_misses(requests, capacity):
    # Enumerate every admissible cache after every access, including bypass.
    costs = {frozenset(): 0}
    for key in requests:
        step = {}
        for state, cost in costs.items():
            value = cost + (key not in state)
            pool = state | {key}
            for size in range(min(capacity, len(pool)) + 1):
                for subset in itertools.combinations(pool, size):
                    nxt = frozenset(subset)
                    step[nxt] = min(step.get(nxt, value), value)
        costs = step
    return min(costs.values())


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.trace = Path(tmp.name) / "trace.csv"

    def test_invalid_cache_segments(self):
        for args in [(1, 1), (2, 3), (0, 1), (-1, 0), (1, -1)]:
            with self.assertRaises(ValueError):
                sim.Cache(*args)

    def test_exact_cold_floor(self):
        for stream in itertools.product(range(3), repeat=6):
            future = sim.future_uses(stream)
            for capacity in range(4):
                floor = sim.offline_misses(future, capacity)
                self.assertEqual(floor, exhaustive_misses(stream, capacity))
                for protected in (0, capacity * 4 // 5):
                    cache = sim.Cache(capacity, protected)
                    self.assertGreaterEqual(sum(not cache.access(x) for x in stream), floor)
                    self.assertLessEqual(len(cache.hot) + len(cache.cold), capacity)

    def test_bypass_and_promotion(self):
        stream = [0, 0, 1, 2, 0]
        self.assertEqual(sim.offline_misses(sim.future_uses(stream), 1), 3)
        cache = sim.Cache(2, 1)
        self.assertEqual([cache.access(x) for x in stream], [False, True, False, False, True])
        cache = sim.Cache(2)
        self.assertEqual([cache.access(x) for x in stream], [False, True, False, False, False])

    def test_queue(self):
        # 1 MB/s, sizes 1 and 2 bytes, latency 10 us per request.
        self.assertEqual(sim.io_ns(0, (1, 2), 1, 10, 4), 0)
        self.assertEqual(sim.io_ns(2, (1, 2), 1, 10, 1), 46000)
        self.assertEqual(sim.io_ns(2, (1, 2), 1, 10, 2), 25000)
        self.assertEqual(sim.io_ns(2, (1, 2), 1, 10, 8), 16000)
        self.assertEqual(sim.io_ns(2, (1, 2), 1, 0, 8), 6000)

    def test_geometry(self):
        self.assertEqual(sim.expert_reads(3), (851968, 425984))
        for bits, total in [(2, 270), (3, 390), (4, 510)]:
            gu, dn = sim.expert_reads(bits)
            self.assertEqual(gu % 4096 + dn % 4096, 0)
            self.assertEqual(40 * 8 * (gu + dn), total * sim.MIB)

    def test_reject_bad_routes(self):
        for rows in ("", "0,0,1", "0,0,0\n0,0,0", "0,0,0\n0,0,2",
                     "0,0,-1\n0,0,1", "0,0,0\n0,1,1", "1,0,0\n1,0,1",
                     "0,0,0,3\n0,0,1", "0,0,A\n0,0,1"):
            self.trace.write_text("token,layer,expert\n" + rows)
            with self.assertRaises(ValueError):
                sim.load_routes(self.trace, 1, 2, 2)
        for header in ("token,layer,expert,expert", "layer,expert"):
            self.trace.write_text(header + "\n0,0,1\n0,0,0")
            with self.assertRaises(ValueError):
                sim.load_routes(self.trace, 1, 2, 2)

    def test_cli(self):
        # Repeated local ID across layers must occupy two separate slots.
        self.trace.write_text("token,layer,expert,weight\n0,0,1,1\n0,1,1,1\n")
        cmd = [sys.executable, str(SCRIPTS / "replay_experts.py"), str(self.trace),
               "--origin", "synthetic", "--layers", "2", "--top-k", "1",
               "--available-mib", "5014", "5015", "5017", "5018"]
        receipt = subprocess.check_output(cmd)
        self.assertEqual(receipt, subprocess.check_output(cmd))
        report = json.loads(receipt)
        self.assertEqual(report["trace_sha256"], hashlib.sha256(self.trace.read_bytes()).hexdigest())
        failed, zero, one, two = report["scenarios"]
        self.assertFalse(failed["fits_fixed_costs"])
        self.assertEqual([x["cache_slots"] for x in (zero, one, two)], [0, 1, 2])
        self.assertEqual(zero["lru"]["repeat"], report["no_cache"])
        self.assertEqual(one["lru"]["repeat"]["misses"], 2)
        self.assertEqual(two["cold_min_misses"], 2)
        self.assertEqual(two["lru"]["cold"]["reads"], 4)
        self.assertEqual(two["lru"]["repeat"]["io_ms_per_token"], 0)
        self.assertEqual(two["segmented_lru"]["repeat"]["hit_fraction"], 1)
        for args in (["--base-mib", "-1"], ["--queue-depth", "0"], ["--top-k", "257"],
                     ["--available-mib", "16385"], ["--bandwidth-mb-s", "0"]):
            trial = subprocess.run(cmd + args, capture_output=True)
            self.assertEqual(trial.returncode, 2)
            self.assertFalse(trial.stdout)


if __name__ == "__main__":
    unittest.main()
