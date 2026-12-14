"""Exercise the optional C adapter against a CPU driver double, never libcuda."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cuda_projection as fixture

sys.path.insert(0, str(fixture.ROOT / "cuda"))
import embed


def main():
    os.chdir(fixture.ROOT)
    # The disabled adapter must compile without the generated PTX or CUDA.
    subprocess.run([os.environ.get("CC", "cc"), "-x", "c", "-fsyntax-only", "cuda/driver.h"],
                   check=True)
    build = fixture.ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as folder:
        tmp = Path(folder)
        ptx = fixture.compile_tests(tmp, {})
        digest = embed.embed(tmp)
        if digest != fixture.digest(ptx):
            raise ValueError("embedded and standalone PTX differ")
        subprocess.run([os.environ.get("CC", "cc"), "-O2", "-ffp-contract=off", "-Wall",
                        "-Wextra", "-Werror", "-DLINFER_ENABLE_CUDA", "-I", str(tmp),
                        "tests/cuda_driver.c", "-Wl,--export-dynamic", "-ldl", "-o",
                        str(tmp / "driver")], check=True)
        for case in fixture.CASES:
            args = list(map(str, case))
            blob = subprocess.check_output([tmp / "oracle", *args], timeout=30)
            subprocess.run([tmp / "driver", *args], input=blob, check=True, timeout=30)
        print(f"PASS driver mock cases={len(fixture.CASES)} ptx_sha256={digest}")


if __name__ == "__main__":
    main()
