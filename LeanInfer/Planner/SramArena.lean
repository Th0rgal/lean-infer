import LeanInfer.Targets.TargetProfile

namespace LeanInfer.Planner

open LeanInfer.Targets

/-- Round `x` up to the next multiple of `align` (returns `x` when `align = 0`). -/
def alignUp (x align : Nat) : Nat :=
  if align == 0 then x else ((x + align - 1) / align) * align

/-- Contiguous byte slice `[offset, offset + byteLen)` inside on-chip SRAM / VTCM. -/
structure SramSlice where
  offset  : Nat
  byteLen : Nat
  deriving Repr, DecidableEq, Inhabited, BEq

namespace SramSlice

def endOffset (s : SramSlice) : Nat :=
  s.offset + s.byteLen

def isAligned (s : SramSlice) (align : Nat) : Bool :=
  decide (0 < align) &&
  decide (s.offset % align == 0) &&
  decide (s.byteLen % align == 0)

def disjointBool (a b : SramSlice) : Bool :=
  decide (a.endOffset ≤ b.offset ∨ b.endOffset ≤ a.offset)

end SramSlice

/-- One double-buffered async user-DMA + HMX compute step inside a fused MoE layer:
    while user-DMA writes `nextExpertIdx`'s weights into `dmaWriteSlice`,
    HMX/HVX reads `activeExpertIdx`'s weights exclusively from `computeReadSlice`. -/
structure DmaPingPongStep where
  stepIdx         : Nat
  activeExpertSlot : Nat
  prefetchSlot?   : Option Nat
  computeReadSlice : SramSlice
  dmaWriteSlice    : SramSlice
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Static zero-allocation SRAM / VTCM arena map for an entire fused decoder layer. -/
structure SramArenaPlan where
  activationResidual  : SramSlice
  dmaPingA            : SramSlice
  dmaPongB            : SramSlice
  deltaNetState       : SramSlice
  qsaScratchAndRouter : SramSlice
  totalBytes          : Nat
  pingPongSteps       : List DmaPingPongStep
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Build `numActiveExperts` alternating ping-pong steps across `pingA` and `pongB`. -/
def buildPingPongSteps (pingA pongB : SramSlice) (numActiveExperts : Nat) : List DmaPingPongStep :=
  go 0 numActiveExperts
where
  go (idx : Nat) : Nat → List DmaPingPongStep
    | 0 => []
    | rem + 1 =>
      let isEven := idx % 2 == 0
      let computeSlice := if isEven then pingA else pongB
      let dmaSlice     := if isEven then pongB else pingA
      let nextSlot?    := if rem > 0 then some (idx + 1) else none
      { stepIdx          := idx
        activeExpertSlot := idx
        prefetchSlot?    := nextSlot?
        computeReadSlice := computeSlice
        dmaWriteSlice    := dmaSlice } :: go (idx + 1) rem

/-- Compile-time static VTCM / SRAM planner.
    Fails closed (`none`) if `target.tileAlignBytes = 0`, `numActiveExperts = 0`, or the aligned
    5-region arena exceeds `target.sramBytes`. -/
def planSramArena
    (target : TargetProfile)
    (actBytes dmaSlotBytes stateBytes scratchBytes : Nat)
    (numActiveExperts : Nat) : Option SramArenaPlan :=
  let align := target.tileAlignBytes
  if align == 0 || numActiveExperts == 0 then
    none
  else
    let actLen     := alignUp (Nat.max actBytes align) align
    let dmaLen     := alignUp (Nat.max dmaSlotBytes align) align
    let stateLen   := alignUp (Nat.max stateBytes align) align
    let scratchLen := alignUp (Nat.max scratchBytes align) align
    let off0 := 0
    let off1 := off0 + actLen
    let off2 := off1 + dmaLen
    let off3 := off2 + dmaLen
    let off4 := off3 + stateLen
    let total := off4 + scratchLen
    if total ≤ target.sramBytes then
      let sAct     : SramSlice := { offset := off0, byteLen := actLen }
      let sPingA   : SramSlice := { offset := off1, byteLen := dmaLen }
      let sPongB   : SramSlice := { offset := off2, byteLen := dmaLen }
      let sState   : SramSlice := { offset := off3, byteLen := stateLen }
      let sScratch : SramSlice := { offset := off4, byteLen := scratchLen }
      some {
        activationResidual  := sAct
        dmaPingA            := sPingA
        dmaPongB            := sPongB
        deltaNetState       := sState
        qsaScratchAndRouter := sScratch
        totalBytes          := total
        pingPongSteps       := buildPingPongSteps sPingA sPongB numActiveExperts
      }
    else
      none

/-- Canonical 8 MiB Hexagon v79/v81 VTCM layout for `Qwen4-35B-A3B` (`1 + 2 + 2 + 1 + 2 = 8 MiB`,
    9 active experts per token = top-8 routed + 1 shared). -/
def planQwen4HexagonVtcm (target : TargetProfile := TargetProfile.sm8750HexagonV79) : Option SramArenaPlan :=
  planSramArena
    target
    (1 * 1024 * 1024)  -- 1 MiB activation + residual stream (up to B=256 x d=2048 FP16)
    (2 * 1024 * 1024)  -- 2 MiB DMA ping-pong slot A & slot B (4 MiB total)
    (1 * 1024 * 1024)  -- 1 MiB Gated DeltaNet recurrent state (32 x 128 x 128 FP16)
    (2 * 1024 * 1024)  -- 2 MiB QSA block-4 FlashAttention & router scratchpad
    9

end LeanInfer.Planner
