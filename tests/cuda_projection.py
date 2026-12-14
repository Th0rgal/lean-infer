"""Offline by default. --gpu-budget-bytes enables bounded real CUDA launches."""
import argparse
from contextlib import ExitStack
import ctypes as C
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "cuda/projection.cu"
ORACLE = "tests/cuda_projection.c"
CASES = [(bits, rows, cols, tokens) for bits in (2, 3, 4, 8)
         for rows, cols, tokens in ((1, 1, 1), (64, 64, 1), (67, 129, 18), (128, 2048, 1))]


def layout(bits, rows, cols, tokens):
    groups = (cols + 63) // 64
    weights = ((rows + 63) // 64) * groups * (512 * bits + 128)
    n = tokens * groups
    return weights, n * 64, n * 4, n * 4, tokens * rows * 4


def digest(data):
    return sha256(data).hexdigest()


def compile_tests(tmp, result):
    include = os.getenv("LEAN_INCLUDE")
    if not include:
        include = subprocess.check_output(["lean", "--print-prefix"], text=True).strip() + "/include"
    host = [os.getenv("CC", "cc"), "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
            "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections", "-I", include,
            ORACLE, "-lm", "-ldl", "-pthread", "-o", str(tmp / "oracle")]
    empty = tmp / "empty-sdk"
    empty.mkdir()
    device = [os.getenv("CUDA_CLANG", "clang++"), "-x", "cuda", "--cuda-device-only",
              f"--cuda-path={empty.resolve()}", "--cuda-gpu-arch=sm_75", "-nocudainc", "-nocudalib", "-ffp-contract=off",
              "-Wall", "-Wextra", "-Werror", "-O3", "-S", KERNEL, "-o", str(tmp / "kernel.ptx")]
    for name, cmd in (("host", host), ("device", device)):
        result[name] = dict(argv=cmd, compiler=subprocess.check_output([cmd[0], "--version"], text=True))
        subprocess.run(cmd, check=True)
    ptx = (tmp / "kernel.ptx").read_bytes()
    for marker in (b".entry linfer_projection(", b"shfl.sync.down.b32", b"cvt.f32.f16"):
        if marker not in ptx:
            raise RuntimeError(f"PTX missing {marker!r}")
    result["ptx_sha256"] = digest(ptx)
    result["oracle_sha256"] = digest((tmp / "oracle").read_bytes())
    return ptx


def run_gpu(ptx, fixtures, result, budget):
    size = max(map(len, fixtures))
    if size > budget:
        raise ValueError(f"need {size} bytes for the device buffer")
    driver = C.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA error {status}")

    call("cuInit", 0)
    dev, version = C.c_int(), C.c_int()
    call("cuDriverGetVersion", C.byref(version))
    call("cuDeviceGet", C.byref(dev), 0)
    name = C.create_string_buffer(256)
    call("cuDeviceGetName", name, len(name), dev)
    uuid = C.create_string_buffer(16)
    call("cuDeviceGetUuid_v2", uuid, dev)
    result["gpu"] = dict(name=name.value.decode(), uuid=uuid.raw.hex(), driver_api=version.value)
    context, module, kernel = C.c_void_p(), C.c_void_p(), C.c_void_p()
    base = C.c_uint64()
    with ExitStack() as cleanup:
        call("cuCtxCreate_v2", C.byref(context), 0, dev)
        cleanup.callback(call, "cuCtxDestroy_v2", context)
        call("cuModuleLoadData", C.byref(module), C.c_char_p(ptx))
        cleanup.callback(call, "cuModuleUnload", module)
        call("cuModuleGetFunction", C.byref(kernel), module, b"linfer_projection")
        call("cuMemAlloc_v2", C.byref(base), C.c_size_t(size))
        cleanup.callback(call, "cuMemFree_v2", base)
        result["gpu_buffer_bytes"] = size
        for case, blob, row in zip(CASES, fixtures, result["cases"], strict=True):
            bits, rows, cols, tokens = case
            widths = layout(*case)
            expected = blob[-widths[-1]:]
            # Poison every output slot so a missing store cannot pass parity.
            data = blob[:-len(expected)] + b"\xff" * len(expected)
            call("cuMemcpyHtoD_v2", base, C.c_char_p(data), C.c_size_t(len(data)))
            values = [C.c_uint64(base.value + sum(widths[:i])) for i in range(5)]
            values.extend(C.c_uint32(x) for x in (bits, rows, (cols + 63) // 64, tokens))
            args = (C.c_void_p * len(values))(*(C.addressof(v) for v in values))
            call("cuLaunchKernel", kernel, (rows + 3) // 4, tokens, 1, 128, 1, 1, 0,
                 C.c_void_p(), args, C.c_void_p())
            call("cuCtxSynchronize")
            result["cuda_completed"] += 1
            actual = C.create_string_buffer(len(expected))
            call("cuMemcpyDtoH_v2", actual, values[4], C.c_size_t(len(expected)))
            row["gpu_sha256"] = digest(actual.raw)
            if actual.raw != expected:
                raise RuntimeError(f"GPU mismatch for {case}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-budget-bytes", type=int, help="opt into CUDA on visible device 0")
    args = parser.parse_args()
    budget = args.gpu_budget_bytes
    if budget is not None and budget < max(sum(layout(*case)) for case in CASES):
        parser.error("device buffer budget too small")
    if sys.byteorder != "little" or C.sizeof(C.c_void_p) != 8:
        parser.error("requires a 64-bit little-endian host")
    os.chdir(ROOT)
    result = dict(complete=False, cuda_completed=0, gpu_budget_bytes=budget, cases=[],
                  start=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  argv=sys.argv, sources={p: digest(Path(p).read_bytes()) for p in
                                         (KERNEL, ORACLE, "c/linfer_host_shim.c", "tests/cuda_projection.py")})
    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            tmp = Path(temp)
            ptx = compile_tests(tmp, result)
            fixtures = []
            for case in CASES:
                blob = subprocess.check_output([str(tmp / "oracle"), *map(str, case)])
                widths = layout(*case)
                if len(blob) != sum(widths):
                    raise RuntimeError(f"fixture size mismatch for {case}")
                fixtures.append(blob)
                result["cases"].append(dict(bits=case[0], rows=case[1], cols=case[2], tokens=case[3],
                                            fixture_sha256=digest(blob), host_sha256=digest(blob[-widths[-1]:])))
            if budget is not None:
                run_gpu(ptx, fixtures, result, budget)
        result["complete"] = True
    finally:
        result["end"] = datetime.now(timezone.utc).isoformat()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
