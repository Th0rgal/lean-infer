# Spec Card — Wave 3 (part 1): Whole-Tree Axiom Audit, Lint Hardening & Strict `verify`

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Wave 3 prerequisite hardening (follow-ups of Wave 2 review `52568b53`, merged `9d32eb4`)
- **Covered Files**:
  - `LeanInfer/Proofs/AuditCore.lean` (new: `allowedPureKernelPrinciples`, `enumerateLeanInferConstants`, `#verify_lean_infer_axioms_closure`; imports only `Lean`)
  - `LeanInfer/Audit/{Driver,Cpu,Hexagon,Packer}.lean` (new `LeanInferAudit` library: one audit root per executable closure)
  - `LeanInfer/Lint/TrustedGate.lean` (token-level native-evaluation ban; audit-coverage check)
  - `LeanInfer/Packer/PackCli.lean` (`verify` covers every container tensor; CLI exit codes)
  - `LeanInfer/Contracts/Wave2.lean`, `LeanInfer/Proofs/Wave2Proofs.lean` (`ZeroPadInert` without the unused hypothesis; `hmxStorageRowDot_eq_ref`)

## 1. Contracts

| Property | Where | Meaning |
| --- | --- | --- |
| **Whole-tree axiom audit** | `LeanInferProofs.lean`, `LeanInfer/Audit/*.lean` | Every constant defined in any `LeanInfer.*` module depends only on `propext`, `Classical.choice`, `Quot.sound`. Five roots cover the tree, because each `lean_exe` root defines `main` and no single file can import all of them. |
| **Audit coverage** | `linfer lint` (`TrustedGate`, step 5) | Lint fails if any `LeanInfer.*` module lies outside the import closure of the five roots, or a `LeanInfer.Audit.*` root does not run `#verify_lean_infer_axioms_closure`. |
| **No native evaluation** | `linfer lint` (`checkLeanHygiene`) | The identifier tokens `native`, `native_decide`, `bv_decide`, `skipKernelTC`, `ofReduceBool`, `ofReduceNat` and `trustCompiler` are rejected after comments and strings are stripped and `«»` quoting is removed, whatever the spacing or line breaks. |
| **`verify` is total** | `linfer-pack verify` | Fails unless the plan names every tensor of the container, and only those tensors. |
| **CLI failures exit 1** | `linfer-pack` | Unknown subcommands and every thrown error print one line and exit `1`; `linfer-pack` with no arguments or `--help` prints usage and exits `0`. |
| **Storage schedule is the contract** | `hmxStorageRowDot_eq_ref` | `hmxStorageRowDot` (cited in `TRUSTED.md`) equals the literal row-major right-hand side of `TileStorageSwizzleEquiv storageIdx`. |

## 2. Evidence

- **Proved**: `hmxStorageRowDot_eq_ref`, `zeroPadInert_holds` (restated); hand lists `23` Wave 1 + `33` Wave 2.
- **Audited**: `LeanInferProofs` `1566` constants (`675` theorems, `22` modules); `LeanInfer.Audit.Driver` `1171` / `13`; `LeanInfer.Audit.Cpu` `888` / `10`; `LeanInfer.Audit.Hexagon` `1081` / `11`; `LeanInfer.Audit.Packer` `1675` / `11`. The union covers every one of the `34` non-root `LeanInfer.*` modules.
- **Negative controls** (each run once against a temporary file, then removed):
  - `decide +native` at end of line before `theorem`, `native := true` on its own line, `set_option debug.skipKernelTC true in`, `bv_decide` and `decide +«native»` in `LeanInfer/Cpu/` each fail `linfer lint` (exit `1`); `def «lean-native-ok»` passes.
  - An unimported `LeanInfer/Cpu/Orphan.lean` fails lint as outside every audit root; deleting the audit command from `LeanInfer/Audit/Packer.lean` fails lint.
  - `verify` with a 2-of-4 tensor plan fails (`blk.0.c ... not covered by the plan`); the full plan passes; a shape mismatch still fails; `linfer-pack bogus` exits `1`.

## 3. Still deferred within Wave 3

- One-layer `hexagon-sim` vs `LeanInferCpu` vs BF16 parity (cosine `>= 0.9995`) and WikiText-2 PPL (`< 5.25`): need the Qwen4 weights on `dgx-spark` (`/mnt/spark-vault`, root-only).
- `LinferManifestSound` iff `checkLinferManifestBool`.
- Reconcile `Qwen4.hcBridgeBytes` (`86` `hc_down_inject` tensors) with the real tensor list.
