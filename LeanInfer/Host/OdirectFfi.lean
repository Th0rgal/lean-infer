/-!
# O_DIRECT FFI bindings

The only `@[extern]` declarations in `lean-infer`. Each symbol is defined by `c/linfer_host_shim.c`
(trusted, locked in `TRUSTED.md`); `linfer lint` checks that the two symbol sets are equal.
-/

namespace LeanInfer.Host

/-- Open a file read-only with `O_DIRECT | O_CLOEXEC`; returns the raw descriptor. -/
@[extern "linfer_odirect_open"]
opaque odirectOpen (path : @& String) : IO UInt32

/-- File size in bytes (`fstat`). -/
@[extern "linfer_odirect_size"]
opaque odirectSize (fd : UInt32) : IO UInt64

/-- Read exactly `len` bytes at `off`. Fails unless `off` and `len` are multiples of 4096,
    `0 < len ≤ 1 MiB`, and the whole range lies before end of file. -/
@[extern "linfer_odirect_pread"]
opaque odirectPread (fd : UInt32) (off : UInt64) (len : USize) : IO ByteArray

/-- Close the descriptor. -/
@[extern "linfer_odirect_close"]
opaque odirectClose (fd : UInt32) : IO Unit

end LeanInfer.Host
