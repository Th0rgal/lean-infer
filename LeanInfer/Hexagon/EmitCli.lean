import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Contracts.VtcmMoe
import LeanInfer.Contracts.DeltaNet
import LeanInfer.Contracts.QsaFlash
import LeanInfer.Hexagon.Lower
import LeanNative.Backend.LLVMAst.PP

namespace LeanInfer.Hexagon

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Contracts
open LeanNative.Backend.LLVMAst.PP

/-- Render the freestanding Hexagon CDSP v79 LLVM IR (`.ll`) for a canonical
    `Qwen4-35B-A3B` fused decoder layer step (`decodeTree 4`, `H = 2048`, `4` HC streams,
    `expertIntermDim = 512`, `expertBytes = 1277952`). -/
def renderQwen4HexagonLayerLL : Option String := do
  let arena ← planQwen4HexagonVtcm TargetProfile.sm8750HexagonV79
  let mod ← lowerFusedLayerModule
    TargetProfile.sm8750HexagonV79
    arena
    (.decodeTree 4)
    2048
    4
    512
    1277952
  pure (ppModule mod)

/-- Qwen4 MoE geometry: 8 MB VTCM, two 2 MB slots, top-8, hidden 2048, interm 512, batch 8.
    Matches `VtcmMoeProofs.qwen4MoeCfg`. BF16 (`elemBytes = 2`), `alignUp128`:
    `actBytes = 32768`, `scratchBytes = 32768`, `gateBytes = 8192`, `upBytes = 8192`,
    `downBytes = 32768`, sum `114688 ≤ 4194304`. -/
def qwen4MoeCfg : MoePingPongConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    slotABase := 0
    slotBBase := 2 * 1024 * 1024
    slotBytes := 2 * 1024 * 1024
    actScratchBase := 4 * 1024 * 1024
    actScratchBytes := 4 * 1024 * 1024
    numExperts := 256
    topK := 8
    maxBatchTokens := 8
    expertWeightBytes := 128 }

def qwen4MoeIds : List Nat := [0, 1, 2, 3, 4, 5, 6, 7]

def qwen4MoeHidden : Nat := 2048

def qwen4MoeInterm : Nat := 512

/-- Qwen4 Gated DeltaNet: 30 layers, 32 value heads, 16 QK heads, `headDim = 128`,
    1 MB pinned state, 64-token chunks. Matches `DeltaNetProofs.qwen4DeltaNetCfg`. -/
def qwen4DeltaNetCfg : DeltaNetVtcmConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    stateBase := 0
    stateBytes := 1024 * 1024
    convStateBase := 1024 * 1024
    convStateBytes := 64 * 1024
    qkvScratchBase := 1024 * 1024 + 64 * 1024
    qkvScratchBytes := 2 * 1024 * 1024
    attnOutBase := 3 * 1024 * 1024 + 64 * 1024
    attnOutBytes := 512 * 1024
    numLayers := 30
    numValHeads := 32
    numQkHeads := 16
    headDim := 128
    maxChunkTokens := 64
    convKernelSize := 4 }

/-- One 64-token tile. The host validates `planDeltaNetChunk` and fills `tree_parent_idx`. -/
def qwen4DeltaNetChunkTokens : Nat := 64

def renderQwen4DeltaNetLL : Option String := do
  let mod ← lowerDeltaNetChunkModule TargetProfile.sm8750HexagonV79 qwen4DeltaNetCfg
    qwen4DeltaNetChunkTokens
  if !isFreestandingHexagonModule TargetProfile.sm8750HexagonV79 cdspLeafExterns mod then
    none
  else
    pure (ppModule mod)

/-- Qwen4 QSA: 10 layers, 16 Q heads, 2 KV heads, `headDim = 256`, `ropeDim = 64`,
    block-4, top-512. Matches `QsaFlashProofs.qwen4QsaCfg`. -/
def qwen4QsaCfg : QsaVtcmConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    qAndGateBase := 0
    qAndGateBytes := 1024 * 1024
    kvNewBase := 1024 * 1024
    kvNewBytes := 128 * 1024
    scratchBase := 1024 * 1024 + 128 * 1024
    scratchBytes := 2 * 1024 * 1024
    attnOutBase := 3 * 1024 * 1024 + 128 * 1024
    attnOutBytes := 512 * 1024
    numLayers := 10
    numQHeads := 16
    numKvHeads := 2
    headDim := 256
    ropeDim := 64
    blockSize := 4
    maxActiveBlocks := 128
    maxBatchTokens := 64
    maxKvSeqLen := 1048576 }

/-- One 64-token prefill tile over the full top-512 selection.
    The host validates `planQsaStep` and fills `active_blocks` and `tree_mask`. -/
def qwen4QsaBatchTokens : Nat := 64

def qwen4QsaKvSeqLen : Nat := 512

def qwen4QsaActiveBlocks : Nat := 128

def renderQwen4QsaLL : Option String := do
  let mod ← lowerQsaFlashModule TargetProfile.sm8750HexagonV79 qwen4QsaCfg
    qwen4QsaBatchTokens qwen4QsaKvSeqLen qwen4QsaActiveBlocks
  if !isFreestandingHexagonModule TargetProfile.sm8750HexagonV79 cdspLeafExterns mod then
    none
  else
    pure (ppModule mod)

def renderQwen4MoePingPongLL : Option String := do
  let mod ← lowerMoePingPongModule TargetProfile.sm8750HexagonV79 qwen4MoeCfg qwen4MoeIds
    qwen4MoeHidden qwen4MoeInterm
  if !isFreestandingHexagonModule TargetProfile.sm8750HexagonV79 cdspLeafExterns mod then
    none
  else
    pure (ppModule mod)

end LeanInfer.Hexagon

def main (args : List String) : IO UInt32 := do
  match args with
  | ["qsa"] =>
    match LeanInfer.Hexagon.renderQwen4QsaLL with
    | some ll =>
      IO.println ll
      return 0
    | none =>
      IO.eprintln "[linfer hexagon-emit] QSA flash lowering failed the freestanding gate"
      return 1
  | ["deltanet"] =>
    match LeanInfer.Hexagon.renderQwen4DeltaNetLL with
    | some ll =>
      IO.println ll
      return 0
    | none =>
      IO.eprintln "[linfer hexagon-emit] DeltaNet chunk lowering failed the freestanding gate"
      return 1
  | ["moe"] =>
    match LeanInfer.Hexagon.renderQwen4MoePingPongLL with
    | some ll =>
      IO.println ll
      return 0
    | none =>
      IO.eprintln "[linfer hexagon-emit] MoE ping-pong lowering failed the freestanding gate"
      return 1
  | [] =>
    match LeanInfer.Hexagon.renderQwen4HexagonLayerLL with
    | some ll =>
      IO.println ll
      return 0
    | none =>
      IO.eprintln "[linfer hexagon-emit] lowerFusedLayerModule failed closed"
      return 1
  | _ =>
    IO.eprintln "Usage: linfer-hexagon-emit [moe | deltanet | qsa]"
    return 1
