# Spec Card — Wave 3 (part 2): Host `O_DIRECT` Shim & Engram Row I/O

- **Files**
  - `c/linfer_host_shim.c` (new trusted C, 80 lines, locked in `TRUSTED.md`)
  - `LeanInfer/Host/OdirectFfi.lean` (new: the only `@[extern]` module in the tree; locked in `TRUSTED.md`)
  - `LeanInfer/Host/EngramIo.lean` (new: `EngramShard.{openPath, readRow, prefetch, prefetchAsync}`)
  - `LeanInfer/Host/HostTestCli.lean` (new `linfer-host-test` executable)
  - `LeanInferHost.lean`, `LeanInfer/Audit/Host.lean` (new opt-in `LeanInferHost` library and audit root)
  - `LeanInfer/Lint/TrustedGate.lean` (FFI gate, Host layering, sixth audit root), `lakefile.lean`

## Contracts

| Property | Where | Statement |
|---|---|---|
| **Planned reads only** | `EngramShard.readRow` | Every read is the `DirectIoReadReq` from `planEngramPageRead` (proved sound in `planEngramPageRead_sound`): one 4096 B page at a page-aligned offset inside the file, then the row's slot of that page. |
| **Fail closed** | `linfer_odirect_pread` | Exactly `len` bytes or an IO error. Rejects non-4096-multiple offsets and lengths, `len = 0`, `len > 1 MiB`, offset overflow and EOF. Never returns partial data or falls back to buffered I/O. |
| **No page cache** | `linfer_odirect_open` | `O_RDONLY \| O_DIRECT \| O_CLOEXEC` (confirmed by `strace`), through a 4096-aligned bounce buffer. |
| **Closed FFI surface** | `linfer lint` (`checkFfiBindings`) | `extern` may appear only in `LeanInfer/Host/OdirectFfi.lean`; there every `extern` token is an `@[extern "sym"]` attribute, no symbol is bound twice, the bound symbols equal the shim's `LEAN_EXPORT` symbols, and each export's C parameter count equals its Lean binder count. The binding module is also line- and FNV-locked in `TRUSTED.md` (lint fails if unlisted), so comment decoys and `attribute [extern …]` / `extern c inline` forms cannot be added without a visible TCB change. |
| **Layering** | `checkCoreLayering` | Core never imports `LeanInfer.Host`, `LeanInferHost` or `LeanSys`. |
| **Axiom audit** | `LeanInfer/Audit/Host.lean` | Every constant of the `linfer-host-test` closure depends only on `propext`, `Classical.choice`, `Quot.sound`. |

## Evidence

- **Build:** 14 targets, 179 jobs, 0 warnings.
- **Audits:** `LeanInferProofs` `1752` constants (`740` theorems, `25` modules); `Driver` `1324` / `15`; `Cpu` `888` / `10`; `Hexagon` `1081` / `11`; `Packer` `1675` / `11`; `Host` `544` / `6`.
- **`linfer-host-test`:** `15/15`. A synthetic 3-page shard (130 rows, last page partly filled) is read back row by row through `O_DIRECT` and matches exactly. Also checked: parallel prefetch (4 workers, input order), async prefetch task, raw 4096 B page; and rejection of misaligned offset and length, zero length, `> 1 MiB`, past-EOF and EOF-straddling reads, out-of-range row and head, short and missing files.
- **Negative controls (lint fails):** an `@[extern]` in `EngramIo.lean`; binding a symbol the shim does not export (and leaving an export unbound); `@[inline, extern "…"]` attribute-list form; a C export with an extra `IO` world parameter (arity mismatch); removing the `TRUSTED.md` lock of `OdirectFfi.lean`; the review's decoy (a real binding replaced by a doc-comment `@[extern "…"]` plus `attribute [extern "…"]`) fails on the stale lock; `import LeanInfer.Host.EngramIo` from `LeanInfer/Planner/DirectIo.lean`.
- `linfer lint`, `linfer-cpu-test` (`71`), `linfer-pack selftest` (`66`) pass.

## Review record

- Smart review `587b58bc` at `827af5e`: cancelled without a verdict (superseded by the ABI fix).
- Smart review `4e7142fb` at `85049fa` (`claude-opus-5-5`): CHANGES_REQUESTED. B1, a comment decoy that bypasses the FFI gate, is fixed by the `TRUSTED.md` lock. Minors fixed: NUL-byte paths, 64-bit `off_t`, test cleanup and fd close on failure, usage rules documented in `EngramIo`. Minors deferred: opaque fd handle and finalizer, binder type checking.

## Not covered

- Device gates (folded Razr): 0 MB page-cache growth, 0 `lmkd` / `adsp_ssr`, UFS latency. These need the device.
- FastRPC session and `rpcmem` doorbell: not in this part (needs the Hexagon SDK `libcdsprpc` headers); `c/linfer_abi.h` is unchanged.
- The bounce-buffer copy (one 4 KB `memcpy` per row) is not yet replaced by reading straight into pinned memory.
