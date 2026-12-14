"""Pin, verify and optionally build the off-device llama.cpp references."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys

UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
PATCH_URL = ("https://huggingface.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF/"
             "raw/8f8d506e318960bc6c18515d2494a270a2755af7/patches/tri-v2.patch")
PATCH_SHA = "9fd9bd68041826daf14dd844d36121a46cbc92020771635e58dae56b62db8c98"
BASE = "dd3417bdc5072487e8d3b2e2e631de29eefd3c23"
PINS = {
    # Git commit followed by tree ID after any patch.
    "upstream": ("0980447e53de96698b19db261baba9a21d6a3707",
                 "e01ab11346ead8dcbe3a14174f43588cdd7940b7"),
    "tri-base": (BASE, "7f2050bafabcb81f85ba11dcfe888d70ccdcace6"),
    "tri-v2": (BASE, "725efa6efb0f36586a7cc7a8c23a3ef17e68705c"),
}
TOOLS = ("llama-server", "llama-bench", "llama-perplexity")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(actual, expected, what):
    if actual != expected:
        raise ValueError(f"{what}: expected {expected}, found {actual}")
    return actual


def prepare(args, out, receipt):
    src = out / "source"
    revision, tree = PINS[args.variant]

    def git(*argv):
        return subprocess.check_output(["git", "-C", src, *argv], encoding="utf-8").strip()

    subprocess.run(["git", "init", "-q", src], check=True)
    if args.local_repo:
        # Protocol v0/v1 can reject unadvertised ancestors. Use v2 for this
        # local fetch only, without modifying either repository's config.
        origin = args.local_repo.resolve(strict=True)
        receipt["local_repo"] = str(origin)
        git("-c", "protocol.version=2", "fetch", "--no-tags", "--depth=1", origin, revision)
    else:
        receipt["upstream"] = UPSTREAM
        git("fetch", "--no-tags", "--depth=1", UPSTREAM, revision)
    git("checkout", "--detach", "FETCH_HEAD")
    receipt["revision"] = verify(git("rev-parse", "HEAD"), revision, "HEAD")
    if args.variant == "tri-v2":
        patch = out / "tri-v2.patch"
        if args.patch:
            receipt["local_patch"] = str(args.patch.resolve())
            patch.write_bytes(args.patch.read_bytes())
        else:
            receipt["patch_url"] = PATCH_URL
            subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                            "-fsSL", PATCH_URL, "-o", patch], check=True)
        receipt["patch_sha256"] = verify(digest(patch), PATCH_SHA, "patch")
        git("apply", "--check", "--index", patch)
        git("apply", "--index", patch)
    receipt["tree"] = verify(git("write-tree"), tree, "source tree")
    git("diff", "--exit-code")
    # These probes identify code paths. Only a weighted run can establish actual use.
    for name, needles in {
        "src/llama-arch.cpp": ['"qwen4exp"'],
        "src/models/qwen4exp.cpp": ["build_ple(", "build_moe_ffn(", "graph_mtp", "build_qsa"],
        "common/speculative.cpp": ['"draft-mtp"'],
        "common/arg.cpp": ['"--spec-draft-n-max"'],
    }.items():
        contents = (src / name).read_text(encoding="utf-8")
        for needle in needles:
            if needle not in contents:
                raise ValueError(f"{name} missing {needle}")
    receipt["perplexity_cpp_sha256"] = digest(src / "tools/perplexity/perplexity.cpp")
    receipt["source_verified"] = True


def object_targets(root):
    """Find the three smoke targets even when CMake batches model sources."""
    wanted = ("qwen4exp.cpp", "llama-mmap.cpp", "ggml-backend.cpp")
    found = {name: [] for name in wanted}
    for row in json.loads((root / "compile_commands.json").read_text(encoding="utf-8")):
        cwd = Path(row["directory"])
        src = cwd / row["file"]
        name = src.name
        if name not in found:
            if not (src.is_relative_to(root) and src.is_file() and src.suffix in (".cpp", ".cxx")
                    and "qwen4exp.cpp" in src.read_text(encoding="utf-8")):
                continue
            name = "qwen4exp.cpp"
        output = row.get("output")
        if not output:  # Older CMake only records the compiler command.
            argv = shlex.split(row["command"])
            output = argv[argv.index("-o") + 1]
        found[name].append(str((cwd / output).resolve().relative_to(root)))
    for name in wanted:
        verify(len(found[name]), 1, f"compile targets for {name}")
    return [found[name][0] for name in wanted]


def build(args, out, receipt):
    root = out / "cmake"
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
             "-DGGML_NATIVE=ON", "-DGGML_OPENMP=ON", "-DGGML_CCACHE=OFF", "-DGGML_METAL=OFF",
             "-DGGML_HEXAGON=OFF", "-DGGML_VULKAN=OFF", "-DLLAMA_BUILD_UI=OFF",
             "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TOOLS=ON",
             "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
             "-DBUILD_SHARED_LIBS=OFF", f"-DGGML_CUDA={'ON' if args.cuda else 'OFF'}"]
    if args.cuda:
        flags.append("-DCMAKE_CUDA_ARCHITECTURES=native")
    receipt["configure"] = ["cmake", "-S", str(out / "source"), "-B", str(root), *flags]
    subprocess.run(receipt["configure"], check=True)
    receipt["toolchain"] = {}
    cache = (root / "CMakeCache.txt").read_text(encoding="utf-8")
    for line in cache.splitlines():
        if line.startswith(("CMAKE_C_COMPILER:", "CMAKE_CXX_COMPILER:", "CMAKE_CUDA_COMPILER:",
                            "CMAKE_COMMAND:", "CMAKE_MAKE_PROGRAM:")):
            name, path = line.split("=", 1)
            if not path or path.endswith("-NOTFOUND"):
                continue
            version = subprocess.check_output([path, "--version"], encoding="utf-8").strip()
            receipt["toolchain"][name.split(":")[0]] = {"path": path, "version": version}
    receipt["compile_commands_sha256"] = digest(root / "compile_commands.json")
    receipt["cmake_cache_sha256"] = digest(root / "CMakeCache.txt")
    if args.stage == "objects":
        targets = object_targets(root)
    else:
        targets = list(TOOLS)
    receipt["build"] = ["cmake", "--build", str(root), "--parallel", "1", "--target", *targets]
    subprocess.run(receipt["build"], check=True)
    if args.stage == "objects":
        receipt["object_sha256"] = {name: digest(root / name) for name in targets}
    else:
        receipt["binary_sha256"] = {}
        for name in TOOLS:
            binary = root / "bin" / name
            help_text = subprocess.check_output([binary, "--help"], stderr=subprocess.STDOUT, timeout=60)
            (out / f"{name}.help").write_bytes(help_text)
            if name == "llama-server":
                for flag in (b"--spec-type", b"--spec-draft-n-max", b"--ctx-size", b"--alias"):
                    if flag not in help_text:
                        raise ValueError(f"server help missing {flag!r}")
            receipt["binary_sha256"][name] = digest(binary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=PINS)
    parser.add_argument("output", type=Path, help="new directory for checkout, build and receipt")
    parser.add_argument("--stage", choices=("source", "objects", "tools"), default="objects")
    parser.add_argument("--local-repo", type=Path, help="existing llama.cpp clone containing the pin")
    parser.add_argument("--patch", type=Path, help="local copy of the exact published tri-v2.patch")
    parser.add_argument("--cuda", action="store_true", help="native GPU build, requires nvcc and GPU")
    args = parser.parse_args()
    if args.patch and args.variant != "tri-v2":
        parser.error("--patch requires tri-v2")
    if args.cuda and args.stage != "tools":
        parser.error("--cuda requires --stage tools")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    receipt = dict(variant=args.variant, stage=args.stage, platform=platform.platform(),
                   started=datetime.now(timezone.utc).isoformat(), complete=False,
                   script_sha256=digest(Path(__file__)))
    try:
        prepare(args, out, receipt)
        if args.stage != "source":
            build(args, out, receipt)
        receipt["complete"] = True
    finally:
        receipt["ended"] = datetime.now(timezone.utc).isoformat()
        (out / "reference.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"reference setup failed: {error}")
