/-!
# O_DIRECT FFI bindings

The only `@[extern]` declarations in `lean-infer`. Each symbol is defined by `c/linfer_host_shim.c`
(trusted, locked in `TRUSTED.md`); `linfer lint` checks that the two symbol sets are equal.
-/

namespace LeanInfer.Host

/-- Open a file read-only with `O_DIRECT | O_CLOEXEC`; returns the raw descriptor. -/
@[extern "linfer_odirect_open"]
opaque odirectOpen (path : @& String) : IO UInt32

/-- Open `path` read-write with `O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC` (mode `0600`). -/
@[extern "linfer_odirect_open_rw"]
opaque odirectOpenRw (path : @& String) : IO UInt32

/-- File size in bytes (`fstat`). -/
@[extern "linfer_odirect_size"]
opaque odirectSize (fd : UInt32) : IO UInt64

/-- Read exactly `len` bytes at `off`. Fails unless `off` and `len` are multiples of 4096,
    `0 < len ≤ 1 MiB`, and the whole range lies before end of file. -/
@[extern "linfer_odirect_pread"]
opaque odirectPread (fd : UInt32) (off : UInt64) (len : USize) : IO ByteArray

/-- Write `data` at `offset` with `pwrite` on an `O_DIRECT` descriptor. Fails unless `offset` and
    `data.size` are positive multiples of 4096. -/
@[extern "linfer_odirect_pwrite"]
opaque odirectPwrite (fd : UInt32) (offset : UInt64) (data : @& ByteArray) : IO Unit

/-- Close the descriptor. -/
@[extern "linfer_odirect_close"]
opaque odirectClose (fd : UInt32) : IO Unit

/-- Open unsigned-PD FastRPC session `uri` on CDSP domain 3. Fails if `libcdsprpc.so` is absent. -/
@[extern "linfer_cdsp_open"]
opaque cdspOpen (uri : @& String) : IO UInt64

/-- Method 0: 32-byte receipt (`magic, arch, hvx_units, vtcm_ok, dma, hmx, hvx, rc_sum`). -/
@[extern "linfer_cdsp_probe"]
opaque cdspProbe (h64 : UInt64) : IO ByteArray

/-- Method 1 super-tile GEMV. `rows` must be a positive multiple of 64 and at most 65536. -/
@[extern "linfer_cdsp_gemv"]
opaque cdspGemv (h64 : UInt64) (fmt rows cols hadBlock : UInt32) (w x : @& ByteArray) : IO ByteArray

/-- Close a FastRPC handle. -/
@[extern "linfer_cdsp_close"]
opaque cdspClose (h64 : UInt64) : IO Unit

end LeanInfer.Host
