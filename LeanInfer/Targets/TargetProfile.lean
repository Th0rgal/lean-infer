namespace LeanInfer.Targets

/-- Supported hardware backend families in `lean-infer`. -/
inductive TargetArch where
  | hexagonV79
  | hexagonV81
  | arm64Neon
  | appleMetal3
  | cudaPtx8
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Static hardware profile parametrizing the compile-time SRAM/VTCM arena solver,
    32-bit vs 64-bit virtual-address bank partitioner, and `O_DIRECT` page alignment. -/
structure TargetProfile where
  arch                 : TargetArch
  name                 : String
  pointerBits          : Nat
  sramBytes            : Nat
  tileAlignBytes       : Nat
  vaWindowBytes        : Nat
  maxPinnedRpcmemBytes : Nat
  directIoPageBytes    : Nat
  llvmTriple           : String
  llvmDataLayout       : String
  deriving Repr, DecidableEq, Inhabited, BEq

namespace TargetProfile

/-- Qualcomm Snapdragon 8 Elite (`SM8750`, Motorola Razr 60 Ultra, 16 GB RAM):
    Hexagon CDSP v79 with 8 MiB VTCM, 128-byte (1024-bit) HVX/HMX vector/tile alignment,
    3.5 GiB per-bank 32-bit FastRPC VA window, and 8.5 GiB dedicated `rpcmem` budget
    (with an alternate `sm8750Safe4G` profile for heavy concurrent Android multitasking). -/
def sm8750HexagonV79 : TargetProfile := {
  arch                 := .hexagonV79
  name                 := "sm8750-hexagon-v79"
  pointerBits          := 32
  sramBytes            := 8 * 1024 * 1024
  tileAlignBytes       := 128
  vaWindowBytes        := 3584 * 1024 * 1024  -- 3.5 GiB
  maxPinnedRpcmemBytes := 8704 * 1024 * 1024  -- 8.5 GiB
  directIoPageBytes    := 4096
  llvmTriple           := "hexagon-unknown-none-elf"
  llvmDataLayout       := "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048"
}

/-- Ultra-safe 3.9 GiB pinned `rpcmem` envelope for 16 GB Android multitasking (`MemAvailable > 2.6 GiB`). -/
def sm8750HexagonV79Safe4G : TargetProfile :=
  { sm8750HexagonV79 with
    name := "sm8750-hexagon-v79-safe4g"
    maxPinnedRpcmemBytes := 3993 * 1024 * 1024 }

/-- Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon CDSP v81, expanded 12 MiB shared SRAM/VTCM). -/
def sm8850HexagonV81 : TargetProfile := {
  sm8750HexagonV79 with
  arch      := .hexagonV81
  name      := "sm8850-hexagon-v81"
  sramBytes := 12 * 1024 * 1024
}

/-- Reference 64-bit ARM64 NEON/SDOT host profile (`dgx-spark`, `m2air`, Razr Oryon host). -/
def arm64HostRef : TargetProfile := {
  arch                 := .arm64Neon
  name                 := "arm64-neon-ref"
  pointerBits          := 64
  sramBytes            := 8 * 1024 * 1024
  tileAlignBytes       := 128
  vaWindowBytes        := 64 * 1024 * 1024 * 1024
  maxPinnedRpcmemBytes := 64 * 1024 * 1024 * 1024
  directIoPageBytes    := 4096
  llvmTriple           := "aarch64-unknown-linux-gnu"
  llvmDataLayout       := "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
}

/-- Apple Silicon Metal 3.0 plugin profile (`m2air`). -/
def appleM2Metal : TargetProfile := {
  arm64HostRef with
  arch           := .appleMetal3
  name           := "apple-m2-metal3"
  sramBytes      := 32 * 1024
  tileAlignBytes := 128
  llvmTriple     := "air64-apple-macosx15.0.0"
}

/-- NVIDIA Grace Blackwell / CUDA PTX 8.0 plugin profile (`dgx-spark`). -/
def nvidiaCudaPtx8 : TargetProfile := {
  arm64HostRef with
  arch           := .cudaPtx8
  name           := "nvidia-cuda-ptx8"
  sramBytes      := 128 * 1024
  tileAlignBytes := 128
  llvmTriple     := "nvptx64-nvidia-cuda"
}

end TargetProfile

end LeanInfer.Targets
