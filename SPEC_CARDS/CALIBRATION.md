# Routed expert calibration

Base `ee153c2` covers the training-only sampler. This card applies to
`scripts/quality_calibrate.py` and `tests/quality_calibrate_test.py`.

Each selection of expert e contributes once to both input moments. For
hidden row x, let g and u be the two halves of its BF16 gate/up projection
and z be act(g) multiplied elementwise by u. Add x² and z² columnwise in
CPU FP64, before routing weights. Store FP32 sums and the integer selection
count. For two rows selecting different experts once each, both experts
have count one, and an unused expert has two zero vectors and count zero.

The eager expert pre-hook uses the original selected indices and reconstructs
z in the same row order. Down counts must match router counts per expert.
Reject invalid router values, incomplete head rows and nonfinite stored
moments. Accept the artifact only after the final rename and digest check.
See [calibration](../docs/CALIBRATION.md) for training pins and entry names.

The tiny CPU test observes actual linear inputs using each down weight
slice's data pointer in an independent forward pass, then compares the
decoded moments and counts. This check covers the pinned eager implementation.
It gives no general proof about other backends or improvement in perplexity.
