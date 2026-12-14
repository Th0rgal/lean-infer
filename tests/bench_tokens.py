"""Check the real Lean exporter with an independent all-byte tokenizer fixture."""
import argparse
import base64
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_cpu as cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--lib", type=Path, default=ROOT / ".lake/build/lib/lean")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tok = Path(folder) / "tiktoken.model"
        tok.write_bytes(b"".join(base64.b64encode(bytes([i])) + f" {i}\n".encode() for i in range(256)))
        prompt = Path(folder) / "prompt"
        prompt.write_text('ā\n<|im_start|> "ok"', encoding="utf-8")
        cfg = dict(model_id="qwen4-35b-a3b-linfer", tg=128, prompt=str(prompt),
                   artifacts=dict(tokenizer=str(tok)), tokenizer_sha256=cpu.bench.digest(tok))
        ids, _ = cpu.encode(cfg, args.lean, args.lib)
        expected = [248045, *b"system\nReasoning effort is set to off.", 248046, 10,
                    248045, *b"user\n", *prompt.read_bytes(), 248046, 10,
                    248045, *b"assistant\n", 248068, 248069]
        if ids != expected:
            raise ValueError("unexpected BOS, message encoding or generation suffix")
        print(f"PASS exact {len(ids)}-token chat prompt")


if __name__ == "__main__":
    main()
