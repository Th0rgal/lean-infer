"""Offline Linux AArch64 comparison of two SDOT kernels in the same process."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "299687d45a866500e35390cf706cd21c1ce6bd42"
SHIM = "c/linfer_host_shim.c"
SOURCE = "tests/arm_dot.c"
DIGEST = "3203f91bffd95efb9b4834db6afc5964570407c7eea06d3bc98c05d5844e42dd"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def baseline(path):
    data = path.read_bytes() if path else subprocess.check_output(
        ["git", "show", BASE + ":" + SHIM], cwd=ROOT)
    if sha(data) != DIGEST:
        raise ValueError("Pinned baseline shim SHA-256 mismatch")
    text = data.decode()
    helper = text[text.index("static inline uint8x16_t expand_plane"):
                  text.index("static inline uint8x16x4_t hq8_unpack")]
    dot = text.index("static void host_gemm_dot(")
    start = text.rindex("#if !defined(__ARM_FEATURE_DOTPROD)", 0, dot)
    kernel = text[start:text.index("\n}", dot) + 2]
    return (helper + kernel + "\n").replace("expand_plane(", "baseline_expand_plane(").replace(
        "host_gemm_dot(", "baseline_host_gemm_dot(")


def snapshot(cpu):
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    files = ("regs/identification/midr_el1", "cpufreq/scaling_governor", "cpufreq/scaling_cur_freq")
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                cpu={f: (base/f).read_text().strip() for f in files if (base/f).is_file()},
                available_kib=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]),
                pressure={p: Path("/proc/pressure", p).read_text().splitlines()
                          for p in ("memory", "cpu") if Path("/proc/pressure", p).is_file()},
                load=os.getloadavg())


def summarize(samples):
    for bits in (2, 3, 4):
        for tokens in (1, 16):
            for rows in (1024, 2048):
                selected = [s for s in samples if (s["bits"], s["tokens"], s["rows"]) == (bits, tokens, rows)]
                if [s["round"] for s in selected] != list(range(1, 22)):
                    raise ValueError("Expected 21 rounds")
                ratios = [s["baseline_ns"]/s["candidate_ns"] for s in selected]
                row = dict(bits=bits, tokens=tokens, rows=rows, cols=selected[0]["cols"],
                           wins=sum(r > 1 for r in ratios), median_ratio=statistics.median(ratios))
                for key in ("baseline_ns", "candidate_ns"):
                    ns = sorted(s[key] for s in selected)
                    row[key] = dict(median=ns[10], p95=ns[19], stdev=statistics.stdev(ns))
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--baseline-shim", type=Path, help="Local copy of pinned source for shallow checkouts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("CPU outside allowed affinity")
    cc = os.environ.get("CC", "cc")
    with tempfile.TemporaryDirectory() as tmp:
        include = Path(tmp, "baseline.inc")
        include.write_text(baseline(args.baseline_shim))
        exe = Path(tmp, "bench")
        cmd = [cc, "-O3", "-Wall", "-Wextra", "-Werror", "-DLINFER_COMPARE_PLANES",
               "-I" + tmp, "-I" + output("lean", "--print-prefix") + "/include",
               "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections", SOURCE,
               "-pthread", "-lm", "-ldl", "-o", str(exe)]
        subprocess.run(cmd, check=True, cwd=ROOT)
        run = ["taskset", "-c", str(args.cpu), str(exe)] + (["--reverse"] if args.reverse else [])
        sha256 = {p: sha((ROOT/p).read_bytes()) for p in (SHIM, SOURCE, "tests/arm_plane.py")}
        sha256.update(baseline=DIGEST, extracted=sha(include.read_bytes()), executable=sha(exe.read_bytes()))
        receipt = dict(baseline=BASE, head=output("git", "rev-parse", "HEAD") if (ROOT/".git").exists() else None,
                       sha256=sha256, compile=cmd, run=run, command=sys.argv, cpu=args.cpu,
                       platform=platform.uname()._asdict(), compiler=output(cc, "--version"),
                       lean=output("lean", "--version"), seed=42, warmup_pairs=1, before=snapshot(args.cpu))
        result = subprocess.run(run, check=True, capture_output=True, text=True, cwd=ROOT)
        receipt["after"] = snapshot(args.cpu)
        samples = [json.loads(line) for line in result.stdout.splitlines()]
        for s in samples:
            s["first"] = "candidate" if (s["round"] & 1) ^ args.reverse else "baseline"
        receipt.update(parity=result.stderr.strip(), samples=samples, summary=list(summarize(samples)))
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print(sha(args.out.read_bytes()), args.out)
    for row in receipt["summary"]:
        print(row["bits"], row["tokens"], row["rows"], round(row["median_ratio"], 3), row["wins"])


if __name__ == "__main__":
    main()
