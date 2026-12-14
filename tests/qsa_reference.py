"""Cross-check host QSA positions against Transformers 5.27.1, offline."""
import json
from pathlib import Path
import sys

import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as model


def main(path):
    expected = {(n, mul) for n in (511, 2048, 2049, 2051, 2052, 2053, 2055, 2056, 4096, 8195)
                for mul in (1, 37)}
    for line in Path(path).read_text().splitlines():
        count, multiplier, ids = line.split(" ", 2)
        n, mul = int(count), int(multiplier)
        expected.remove((n, mul))
        scores = ((torch.arange(n // 4) * mul) % 4099).float().view(1, 1, -1)
        ref = model.select_compression_indices(
            scores, torch.arange(n + 1).view(1, -1), budget=2048, group_size=4
        )
        if sorted(ref[ref >= 0].tolist()) != json.loads(ids):
            raise ValueError(f"Different key set at length {n}, multiplier {mul}")
    if expected:
        raise ValueError(f"Missing cases {sorted(expected)}")
    print("QSA key-set parity passed for 20 cases")


if __name__ == "__main__":
    main(sys.argv[1])
