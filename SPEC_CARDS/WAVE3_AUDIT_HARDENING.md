# Spec Card — Wave 3 (part 1): Whole-Tree Axiom Audit, Lint Hardening, Strict `verify` & Container Validator Contract

- **Repository**: `Th0rgal/lean-infer`
- **Track**: Wave 3 prerequisite hardening (follow-ups of Wave 2 review `52568b53`, merged `9d32eb4`)
- **Covered Files**:
  - `LeanInfer/Proofs/AuditCore.lean` (new: `allowedPureKernelPrinciples`, `enumerateLeanInferConstants`, `#verify_lean_infer_axioms_closure`; imports only `Lean`)
  - `LeanInfer/Audit/{Driver,Cpu,Hexagon,Packer}.lean` (new `LeanInferAudit` library: one audit root per executable closure)
  - `LeanInfer/Lint/TrustedGate.lean` (token-level native-evaluation ban; audit-coverage check)
  - `LeanInfer/Packer/PackCli.lean` (`verify` covers every container tensor; CLI exit codes)
  - `LeanInfer/Contracts/Wave2.lean`, `LeanInfer/Proofs/Wave2Proofs.lean` (`ZeroPadInert` without the unused hypothesis; `hmxStorageRowDot_eq_ref`)
  - `LeanInfer/Contracts/LinferManifest.lean` (new, default library: `LinferManifestSound`, `LinferValidatorExact`), `LeanInfer/Proofs/LinferManifestProofs.lean` (new)

## 1. Contracts

| Property | Where | Meaning |
| --- | --- | --- |
| **Whole-tree axiom audit** | `LeanInferProofs.lean`, `LeanInfer/Audit/*.lean` | Every constant defined in any `LeanInfer.*` module depends only on `propext`, `Classical.choice`, `Quot.sound`. Five roots cover the tree, because each `lean_exe` root defines `main` and no single file can import all of them. |
| **Audit coverage** | `linfer lint` (`TrustedGate`, step 5) | Lint fails if any `LeanInfer.*` module lies outside the import closure of the five roots, or a `LeanInfer.Audit.*` root does not run `#verify_lean_infer_axioms_closure`. |
| **No native evaluation** | `linfer lint` (`checkLeanHygiene`) | The identifier tokens `native`, `native_decide`, `bv_decide`, `skipKernelTC`, `ofReduceBool`, `ofReduceNat` and `trustCompiler` are rejected after comments and strings are stripped and `«»` quoting is removed, whatever the spacing or line breaks. |
| **`verify` is total** | `linfer-pack verify` | Fails unless the plan names every tensor of the container, and only those tensors. |
| **CLI failures exit 1** | `linfer-pack` | Unknown subcommands and every thrown error print one line and exit `1`; `linfer-pack` with no arguments or `--help` prints usage and exits `0`. |
| **Container validator is exact** | `LinferValidatorExact` (`LeanInfer/Contracts/LinferManifest.lean`) | `checkLinferManifestBool target m = true` iff `LinferManifestSound target m`: page-aligned data offset after the directory; unique bank ids and tensor names; pairwise-disjoint banks; pinned bytes within the rpcmem budget; each bank after the directory, whole direct-I/O pages, within one VA window (and `< 2^31` on 32-bit targets); in-bank tensors pairwise disjoint; each tensor validly named, non-empty, exactly `tiledBytes` long, with a power-of-two `hadBlock ≥ 64` dividing `cols` for `hq2Had`/`hq3Had` (mandatory) or optionally `0` / power-of-two `≥ 64` dividing `cols` for `hq4Tile` (else `0`), tile-aligned and inside its bank. |
| **Storage schedule is the contract** | `hmxStorageRowDot_eq_ref` | `hmxStorageRowDot` (cited in `TRUSTED.md`) equals the literal row-major right-hand side of `TileStorageSwizzleEquiv storageIdx`. |

## 2. Evidence

- **Proved**: `hmxStorageRowDot_eq_ref`, `zeroPadInert_holds` (restated), `linferValidatorExact_holds`; refuted mutants `noOverlapCheckMutant_not_exact` (drops the in-bank overlap check) and `rejectAllMutant_not_exact`; hand lists `23` Wave 1 + `36` Wave 2/3.
- **Audited**: `LeanInferProofs` `1752` constants (`740` theorems, `25` modules); `LeanInfer.Audit.Driver` `1318` / `15`; `LeanInfer.Audit.Cpu` `888` / `10`; `LeanInfer.Audit.Hexagon` `1081` / `11`; `LeanInfer.Audit.Packer` `1675` / `11`. The union covers every one of the `36` non-root `LeanInfer.*` modules.
- **Negative controls** (each run once against a temporary file, then removed):
  - `decide +native` at end of line before `theorem`, `native := true` on its own line, `set_option debug.skipKernelTC true in`, `bv_decide` and `decide +«native»` in `LeanInfer/Cpu/` each fail `linfer lint` (exit `1`); `def «lean-native-ok»` passes.
  - An unimported `LeanInfer/Cpu/Orphan.lean` fails lint as outside every audit root; deleting the audit command from `LeanInfer/Audit/Packer.lean` fails lint.
  - `verify` with a 2-of-4 tensor plan fails (`blk.0.c ... not covered by the plan`); the full plan passes; a shape mismatch still fails; `linfer-pack bogus` exits `1`.

## 3. Still deferred within Wave 3

- One-layer `hexagon-sim` vs `LeanInferCpu` vs BF16 parity (cosine `>= 0.9995`) and WikiText-2 PPL (`< 5.25`): need the Qwen4 weights on `dgx-spark` (`/mnt/spark-vault`, root-only).
- The byte-level decoder `decodeAndValidateLinferDirectory?` is not modeled (tested only).
- Reconcile `Qwen4.hcBridgeBytes` (`86` `hc_down_inject` tensors) with the real tensor list.

## Follow-up (Wave 3 part 3): elaboration-time code execution

From review `d0f56896` (PR #4), minor finding 2: the `extern` / `implemented_by` bans were textual, so
elaboration-time metaprogramming could assemble a forbidden attribute from strings.

| Property | Where | Statement |
|---|---|---|
| **No elaboration-time code outside the audit** | `checkLeanHygiene` | Tokens `run_cmd`, `run_elab`, `run_meta`, `by_elab`, `elab`, `elab_rules`, `macro`, `macro_rules`, `syntax`, `initialize`, `builtin_initialize`, `simproc`, `simproc_decl`, `dsimproc`, `dsimproc_decl`, `runParserCategory`, `evalExpr`, `evalConst`, `addDecl`, `addAndCompile` are rejected in every Lean file. `import Lean` (or `Lean.*`) is rejected outside `LeanInfer/Proofs/{AuditCore,AxiomAudit}.lean`. |
| **Audit modules locked** | `TRUSTED.md`, `runLintGates` | `AuditCore.lean` and `AxiomAudit.lean` (the only files allowed `elab` and `import Lean`) are line- and FNV-locked; lint fails if either is unlisted or stale. |

- **Negative controls (lint fails):** each of `run_cmd`, `macro`, `syntax`, `initialize`, `elab`, `simproc` appended to `LeanInfer/Planner/DirectIo.lean`; `import Lean` in `LeanInfer/Cpu/TileRef.lean`; a one-line edit to `AuditCore.lean`.

### Review `8b89ece6` (CHANGES): allowlists instead of token bans

The token bans missed `@[init]` (prelude-only, runs IO at import) and `import Lean` written across
lines, several per line, `public import`, or reached transitively (`AuditCore`, `LeanNative.IR.*`).

| Property | Where | Statement |
|---|---|---|
| **Attribute allowlist** | `attributeNames`, `allowedAttributes` | Every `@[…]` / `attribute […]` item (comma-split, `local`/`scoped`/`-` stripped) must be a pure elaboration hint (`simp`, `inline`, `reducible`, `ext`, …). `init`, `builtin_init`, `export`, `csimp`, `command_elab`, … are rejected; `extern` only in `OdirectFfi.lean`; `default_target` only in `lakefile.lean`. |
| **`#`-command allowlist** | `allowedHashTokens` | Only `#check`, `#print` and the `#verify_lean_infer_axioms*` audit commands; `#eval`, `#reduce`, `#guard`, … rejected. |
| **Token-level import header** | `splitHeader` | Imports are read from the whole whitespace-token header (multi-line, multi-module, `public`/`meta`/`all`), ending at the first keyword or non-identifier token, as Lean's header parser does. |
| **Import allowlist** | `checkLeanHygiene` | Outside the locked audit modules and `lakefile.lean`, imports must be `Init*`, `LeanInfer*`, `LeanNative.*` or `LeanSys.*`. `LeanInfer.Proofs.{AuditCore,AxiomAudit}`, `LeanInfer.Audit.*` and `LeanInferProofs` (which re-export `Lean`) only in the six audit roots. |
| **Audit roots are inert** | `auditRootFiles` | Each audit root contains only imports and exactly one `#verify_lean_infer_axioms*` command. |
| **External closure** | `runLintGates` 3c | The pinned `lean-native` / `lean-sys` sources imported by the repo are followed transitively; any path to a module outside `Init`, `LeanNative.*`, `LeanSys.*` (e.g. `Lean.Compiler.*`) fails lint. |

- **Negative controls (lint fails), 13 cases:** `@[init]`, `@[  init  ]`, `@[simp, builtin_init x]`,
  `attribute [local export foo]`, `@[csimp]`, `#guard`, `#reduce`, `import\n  Lean.Elab.Command`,
  `import Init Lean.Elab.Command`, `public import Lean`, `import LeanInfer.Proofs.AuditCore`,
  `import LeanNative.IR.LCNFIngest` (transitive `Lean.Compiler.*`), and an extra `def` in
  `LeanInfer/Audit/Driver.lean`. `@[simp]` is accepted.
- `linfer-host-test` cleanup now attempts removal of both temp files independently, and also when writing them fails.

### Review `70b91300` (CHANGES): whitespace and mid-identifier `#`

`attributeNames` skipped only space/LF/tab after `attribute`, so Lean's `attribute\r\n[init f] x`
was invisible. `isIdentChar` included `'#'`, so `trivial#eval` / `trivial#reduce` were one token
that did not start with `#` and missed `allowedHashTokens`.

| Property | Where | Statement |
|---|---|---|
| **All whitespace after `attribute`** | `attributeNames` | After `attribute`, every `Char.isWhitespace` (including `'\r'`) is skipped before `[`, so `attribute\r\n[init f]` is allowlist-checked. `@[` is matched as one token (see review `ff7ae95e`). |
| **Uniform word split** | `wsWords` | Every `Char.isWhitespace` becomes `' '` before splitting. Import header, attribute items, Core layering, and the audit-root command checks all go through `wsWords`. |
| **`#` always starts a token** | `tokenizeCleanLean` | `'#'` is not an identifier character. It ends any token in progress and starts a new token beginning with `'#'` (`trivial#eval` → `trivial`, `#eval`). `checkLeanHygiene`'s `#`-command allowlist reads these tokens, not a `wsWords`-only scan. |

- **Negative controls (lint fails):** `attribute\r\n[init f] x`, `trivial#eval IO.println "PWN"`, `trivial#reduce 1`.

### Review `ff7ae95e` (CHANGES): guillemets, one-line imports, `@[` token

Lean 4.36 rejects `@ [init f]` (`unexpected token '@'`): `@[` is one token, so skipping whitespace
between `@` and `[` is not needed and falsely flags as-patterns (`xs @ [a, b]`). `Char.isWhitespace`
is `' '`, `'\t'`, `'\n'`, `'\r'` only (not VT/FF).

| Property | Where | Statement |
|---|---|---|
| **Guillemets hide brackets and commas** | `attributeNames` | `body` and the top-level comma splitter track `inGuillemet` (`«` sets it, `»` clears it) and ignore `[`, `]`, `(`, `)`, `,` while it is set, so `@[simp «]», init evil]` still sees `init`. |
| **`@[` is one token** | `attributeNames` | `@` opens an attribute only when the next character is `[`. |
| **`attribute` word boundary** | `attributeNames` | `attribute` matches only when the preceding character (if any) is not an identifier character and the following one is not either, so `def my_attribute [Inhabited α]` is not an attribute. |
| **Core layering uses the import header** | `checkCoreLayering` | Forbidden Core imports are read from `parseImports` (the whole token-level header), not the first `import` of each line, so `import LeanInfer.IR.BlockGraph import LeanInfer.Host.EngramIo` and `import\n  LeanInfer.Host.EngramIo` are both caught. |

- **Negative controls (lint fails):** `@[simp «]», init evil]`, `import LeanInfer.IR.BlockGraph import LeanInfer.Host.EngramIo`, `import\n  LeanInfer.Host.EngramIo`, `attribute\r\n[init f] x`, `trivial#eval IO.println "PWN"`. `xs @ [a, b]` and `def my_attribute [Inhabited α]` raise no attribute error.

### Review `22e5772a` (CHANGES): guillemet-escaped module names

`isModuleNameChar` accepts `«` and `»`, so `import LeanInfer.Proofs.«AuditCore»` and
`import LeanInfer.«Host».EngramIo` were collected verbatim. `startsWith "LeanInfer"` then succeeded
without equaling `LeanInfer.Proofs.AuditCore` or starting with `LeanInfer.Host`.

| Property | Where | Statement |
|---|---|---|
| **Guillemets stripped from import names** | `splitHeader` | Each collected module token is stored as `(t.replace "«" "").replace "»" ""`. The result must be non-empty and must not start with `.`; otherwise the header ends. `parseImports` and `checkCoreLayering` therefore see `LeanInfer.Proofs.AuditCore` and `LeanInfer.Host.EngramIo`. |
| **Guillemet attributes stay off the allowlist** | `checkLeanHygiene` | `attributeNames` keeps the raw name (`init«evil»`). That string is not in `allowedAttributes`, so `@[init«evil»]` is a forbidden attribute. |

- **Negative controls (lint fails, exit 1):** `import LeanInfer.Proofs.«AuditCore»` (re-exports `Lean`); `import LeanInfer.«Host».EngramIo` in a Core file (`checkCoreLayering`); `@[init«evil»]` (forbidden attribute).
