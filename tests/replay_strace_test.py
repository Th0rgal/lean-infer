"""Small sparse v2 directory fixture with independent, literal byte offsets."""
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import replay_strace as convert


EMBED = 69632
GU, DN = 851968, 425984
BANK = 4096 + 2 * EMBED + 4096
LAYER = 4 * (GU + DN)
PATH = "/capture/qwen.linfer"


def fixture(path, bad_shape=False):
    # Two embedding tiles at offset 128, two layers, four experts per layer.
    def tensor(name, tag, rows, cols, bank, off, size):
        return struct.pack("<64sIH2xIIIIQQ24x", name.encode(), 0, tag, 64, rows,
                           cols, bank, off, size)
    table = struct.pack("<IIIIQQ", 0, 0, 0, 1, 4096, BANK - 4096)
    table += struct.pack("<IIIIQQ", 1, 1, 0, 1, BANK, 2 * LAYER)
    table += tensor("tok_embd", 2, 128, 2048, 0, 128, 2 * EMBED)
    for layer in range(2):
        prefix = f"b.{layer}.moe."
        table += tensor(prefix + "exp_gu", 1, 4096 + bad_shape, 2048,
                        1, LAYER * layer, 4 * GU)
        table += tensor(prefix + "exp_dn", 1, 8192, 512,
                        1, LAYER * layer + 4 * GU, 4 * DN)
    header = struct.pack("<8sIIIIQ24x", b"LEANINFR", 2, 0, 2, 5, 4096)
    with path.open("wb") as f:
        f.write(header + struct.pack("<II", zlib.crc32(header), zlib.crc32(table)) + table)
        f.truncate(BANK + 2 * LAYER)


def reads():
    # Prompt of two tokens then one scalar decode, each with two layers.
    for prompt in [True, False]:
        if prompt:
            yield 1, 4096, EMBED + 4096
        yield 1, 4096 + EMBED, EMBED + 4096
        for layer in range(2):
            for eid in ([0, 1, 3] if prompt else [2, layer]):
                start = BANK + layer * LAYER
                yield eid + 1, start + eid * GU, GU
                yield eid + 1, start + 4 * GU + eid * DN, DN


def lines():
    return [f'{tid} pread64(42<{PATH}>, ""..., {size}, {off}) = {size}\n'
            for tid, off, size in reads()]


class TraceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "tiny.linfer"
        fixture(self.model)
        self.response = {"usage": {"prompt_tokens": 2, "completion_tokens": 2},
                         "linfer_telemetry": {"mtp_steps": 1, "mtp_accepted": 0}}
        self.expected = [(0, 0, 2), (0, 0, 0), (0, 1, 2), (0, 1, 1)]

    def extract(self, log, path=PATH):
        spans, bits = convert.directory(self.model, 2, 4)
        self.assertEqual(bits, 3)
        return convert.decode(convert.route_groups(log, path, spans), self.response, 2, 4, 2)

    def test_out_of_order_completion(self):
        log = lines()
        # Thread 3 enters first and returns after thread 1 has finished.
        log[-8:-4] = [f"3 pread64(42<{PATH}> <unfinished ...>\n", *log[-6:-4],
                      f'3 <... pread64 resumed>, ""..., {GU}, {BANK + 2 * GU}) = {GU}\n',
                      log[-7]]
        log.insert(0, log[0].replace(PATH, "/capture/engram"))
        self.assertEqual(self.extract(log), self.expected)

    def test_split_after_comma(self):
        for before in (" ", "  "):
            for after in ("", " "):
                log = lines()
                start, end = log[0].split(", ", 1)
                log[:1] = [start + "," + before + "<unfinished ...>\n",
                           "1 <... pread64 resumed>" + after + end]
                self.assertEqual(self.extract(log), self.expected)

    @unittest.skipUnless(shutil.which("strace") and sys.platform == "linux", "needs Linux strace")
    def test_threaded_capture(self):
        log = self.model.with_suffix(".threaded")
        read = """
import os, sys, threading
fd = os.open(sys.argv[1], os.O_RDONLY)
barrier = threading.Barrier(4)
def worker(i):
    for j in range(16):
        barrier.wait()
        os.pread(fd, 4096, 4096 * i)
threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
for t in threads: t.start()
for t in threads: t.join()
"""
        subprocess.run(["strace", "-f", "-qq", "-s", "0", "-yy", "-e", "trace=pread64",
                        "-e", "signal=none", "-o", str(log), sys.executable, "-c", read,
                        str(self.model)], check=True, timeout=30)
        rows = list(convert.model_reads(log.read_text().splitlines(), str(self.model)))
        self.assertEqual(len({tid for _, tid, _, _ in rows}), 4)
        self.assertCountEqual([(off, size) for _, _, off, size in rows],
                              [(4096 * i, 4096) for i in range(4)] * 16)

    def test_unrelated_results(self):
        for result in ['"", 4096, 0) = 0', '0x1234, 4096, 0) = -1 EIO (Input/output error)']:
            extra = f'3 pread64(42</other>, {result}\n'
            self.assertEqual(self.extract([extra] + lines()), self.expected)
            with self.assertRaises(ValueError):
                self.extract([extra.replace("/other", PATH)] + lines())
        self.response["linfer_telemetry"]["mtp_accepted"] = False
        with self.assertRaises(ValueError):
            self.extract(lines())

    def test_cli_rejects_nonproduction_shape(self):
        run = subprocess.run([sys.executable, "-B", convert.__file__, self.model,
                              "unused.log", "unused.json", "--mtp-width", "1"],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn("error:", run.stderr)
        self.assertNotIn("unused.log", run.stderr.split("error:")[-1])
        self.assertEqual(run.stdout, "")

    def test_invalid_sequences(self):
        log = lines()
        for bad in [log[:-1], log[:-2], log[1:], log[:1] + log, log + log,
                    log[:-2] + log[-4:-2], log[:-2] + log[-2:][::-1],
                    log[:-1] + [log[-1].replace("= 425984", "= 0")],
                    log[:-1] + [log[-1].replace("425984", "4096")],
                    log[:-1] + [log[-1].replace("2 pread", "1 pread")],
                    log + ["3 pread64(42 <unfinished ...>\n"]]:
            with self.assertRaises(ValueError):
                self.extract(bad)
        self.response["linfer_telemetry"]["mtp_accepted"] = 1
        with self.assertRaises(ValueError):
            self.extract(log)

    def test_invalid_metadata(self):
        with self.model.open("r+b") as f:
            f.seek(101)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "CRC"):
            self.extract(lines())
        fixture(self.model, bad_shape=True)
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.extract(lines())

    @unittest.skipUnless(shutil.which("strace") and sys.platform == "linux", "needs Linux strace")
    def test_linux_capture(self):
        log = self.model.with_suffix(".log")
        read = "import os,sys; f=os.open(sys.argv[1],0); " + "; ".join(
            f"os.pread(f,{size},{off})" for _, off, size in reads())
        subprocess.run(["strace", "-f", "-qq", "-s", "0", "-yy", "-e", "trace=pread64",
                        "-e", "signal=none", "-o", str(log), sys.executable, "-c", read,
                        str(self.model)], check=True)
        self.assertEqual(self.extract(log.read_text().splitlines(), str(self.model)), self.expected)


if __name__ == "__main__":
    unittest.main()
