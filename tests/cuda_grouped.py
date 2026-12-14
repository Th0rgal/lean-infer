"""Check the embedded grouped PTX ABI and scalar parity offline."""
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cuda"))
import embed

ORACLE = "tests/cuda_grouped.c"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check_ptx(tmp):
    expected = embed.embed(tmp)
    header = (tmp / "linfer_cuda_ptx.h").read_text(encoding="ascii")
    data = bytes(map(int, re.findall(r"\d+", header.split("{", 1)[1])))
    if data[-1] != 0 or sha256(data[:-1]).hexdigest() != expected:
        raise ValueError("embedded PTX bytes changed")
    entry = re.search(rb"\.entry linfer_grouped_projection\((.*?)\)[^{]*\{(.*?)\}", data, re.S)
    if entry is None or re.findall(rb"\.param\s+\.(\w+)", entry[1]) != (
            [b"u64"] * 6 + [b"u32"] * 6 + [b"u64"] * 2):
        raise ValueError("unexpected grouped PTX ABI")
    for marker in (b"shfl.sync.down.b32", b"cvt.f32.f16"):
        if marker not in entry[2]:
            raise ValueError(f"grouped PTX missing {marker!r}")
    return expected


def main():
    if len(sys.argv) != 1 or sys.byteorder != "little" or struct.calcsize("P") != 8:
        sys.exit("run without arguments on a little-endian 64-bit host")
    os.chdir(ROOT)
    cc, clang = os.getenv("CC", "cc"), os.getenv("CUDA_CLANG", "clang++")
    result = dict(complete=False, cuda_completed=0, cases=[], argv=sys.argv,
                  start=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  compilers={c: subprocess.check_output([c, "--version"], text=True) for c in (cc, clang)},
                  sources={p: digest(p) for p in (ORACLE, "cuda/projection.cu", "cuda/embed.py",
                                                  "tests/cuda_grouped.py")})
    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            tmp = Path(folder)
            result["ptx_sha256"] = check_ptx(tmp)
            compiler = [cc, "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                        ORACLE, "-o", str(tmp / "oracle")]
            result["compile"] = compiler
            subprocess.run(compiler, check=True)
            result["oracle_sha256"] = digest(tmp / "oracle")
            output = io.BytesIO(subprocess.check_output([tmp / "oracle"], timeout=60))
            for _ in range(20):
                bits, rows, cols, inputs, experts, hits, pitch, size = struct.unpack("<8I", output.read(32))
                data = output.read(rows * hits * 4)
                if len(data) != rows * hits * 4:
                    raise ValueError("truncated output")
                result["cases"].append(dict(bits=bits, rows=rows, cols=cols, inputs=inputs,
                                            experts=experts, hits=hits, pitch=pitch, bytes=size,
                                            host_sha256=sha256(data).hexdigest()))
            if output.read(1):
                raise ValueError("trailing output")
        result["complete"] = True
    finally:
        result["end"] = datetime.now(timezone.utc).isoformat()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
