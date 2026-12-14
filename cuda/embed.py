"""Generate linfer_cuda_ptx.h from the checked-in projection at build time."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE_SHA256 = "6f7530f0d378cd50a08699dd7e0b1d3ddc71c0857769b65fab52099a0e7b8d63"


def embed(directory):
    source = Path(__file__).with_name("projection.cu").read_bytes()
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("unrecognized projection.cu")
    # Compile exactly the bytes checked above. No runtime PTX path.
    # Even -nocudainc -nocudalib lets Clang diagnose an unrelated host SDK.
    with tempfile.TemporaryDirectory() as empty:
        argv = [os.getenv("CUDA_CLANG", "clang++"), "-x", "cuda", "--cuda-device-only",
                f"--cuda-path={empty}", "--cuda-gpu-arch=sm_75", "-nocudainc", "-nocudalib", "-ffp-contract=off",
                "-Wall", "-Wextra", "-Werror", "-O3", "-S", "-", "-o", "-"]
        ptx = subprocess.check_output(argv, input=source)
    if b".entry linfer_projection(" not in ptx or b"\0" in ptx:
        raise ValueError("unexpected PTX output")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "linfer_cuda_ptx.h").open("x", encoding="ascii") as output:
        output.write("static const unsigned char linfer_cuda_ptx[] = {\n")
        for i in range(0, len(ptx), 32):
            output.write(",".join(map(str, ptx[i:i+32])) + ",\n")
        output.write("0};\n")
    return sha256(ptx).hexdigest()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 cuda/embed.py NEW_INCLUDE_DIR")
    print("ptx_sha256=" + embed(Path(sys.argv[1])))
