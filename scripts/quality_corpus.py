#!/usr/bin/env python3
"""Reproduce the exact Qwen4 PPL corpus from hash-pinned local inputs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile


ARCHIVE = "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"
RAW = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
PREPROCESSOR = "a44020374b172159bf5be80a64d2c4194c9d5c77284f696ac666361338c8da7d"
CORPUS = "9971cc81cf2e5429c48844a0e64b1b32f333486d28d9407a17f76aad3e1b761a"
TOKENIZER = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
PREFIX = "f2637866b2783397da8ab3a81fb51bfd52269a1d4ff148fa07dee7536c198246"


def checked(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{label} SHA-256 mismatch")
    return data


def prepare(archive, script):
    with zipfile.ZipFile(io.BytesIO(checked(archive, ARCHIVE, "archive"))) as z:
        raw = checked(z.read("wikitext-2-raw/wiki.test.raw"), RAW, "raw test")
    # Compile only the exact, reviewed upstream bytes. Never reopen the path.
    namespace = {}
    exec(compile(checked(script, PREPROCESSOR, "lm-eval preprocessor"),
                 "preprocess_wikitext.py", "exec"), namespace)
    text = namespace["wikitext_detokenizer"]({"page": raw.decode("utf-8")})
    return checked(text.encode("utf-8"), CORPUS, "detokenized test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "preprocessor", "tokenizer", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--tokens", type=Path, help="verify a previously exported 4096-ID prefix")
    args = parser.parse_args()
    try:
        checked(args.tokenizer.read_bytes(), TOKENIZER, "tiktoken.model")
        data = prepare(args.archive.read_bytes(), args.preprocessor.read_bytes())
        if args.tokens:
            checked(args.tokens.read_bytes(), PREFIX, "token prefix")
        with args.output.open("xb") as f:
            f.write(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(dict(archive_sha256=ARCHIVE, raw_sha256=RAW, preprocessor_sha256=PREPROCESSOR,
                          corpus_sha256=CORPUS, tokenizer_sha256=TOKENIZER,
                          verified_prefix_sha256=PREFIX if args.tokens else None,
                          bytes=len(data)), sort_keys=True))


if __name__ == "__main__":
    main()
