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
  decide (0 < s.byteLen) &&
  decide (s.offset % align == 0) &&
  decide (s.byteLen % align == 0)

def separatedBy (a b : SramSlice) (guardBytes : Nat) : Bool :=
  decide (a.endOffset + guardBytes ≤ b.offset ∨ b.endOffset + guardBytes ≤ a.offset)

end SramSlice

/-- One double-buffered async user-DMA + HMX compute step inside a fused MoE layer.
    Protocol:
    - Before step 0, a prologue DMA submits expert slot 0 into `dmaPingA` (DMA channel 0).
    - At step `k`:
      1. Wait on DMA channel `waitDmaChannel` (`k % 2`), guaranteeing `computeReadSlice` is ready.
      2. If `prefetchSlot? = some (k + 1)`, submit async DMA of slot `k + 1` into `dmaWriteSlice`
         on channel `(k + 1) % 2`.
      3. Execute HMX/HVX compute for `activeExpertSlot = k` reading exclusively `computeReadSlice`. -/
structure DmaPingPongStep where
  stepIdx          : Nat
  activeExpertSlot : Nat
  waitDmaChannel   : Nat
  prefetchSlot?    : Option Nat
  prefetchChannel? : Option Nat
  computeReadSlice : SramSlice
  dmaWriteSlice    : SramSlice
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Static zero-allocation SRAM / VTCM arena map for an entire fused decoder layer,
    with inter-region guard bands preventing 128-byte HVX vector over-read races. -/
structure SramArenaPlan where
  activationResidual  : SramSlice
  dmaPingA            : SramSlice
  dmaPongB            : SramSlice
  deltaNetState       : SramSlice
  qsaScratchAndRouter : SramSlice
  guardBytes          : Nat
  totalBytes          : Nat
  prologueLoadSlice   : SramSlice
  prologueChannel     : Nat
  numActiveExperts    : Nat
  pingPongSteps       : List DmaPingPongStep
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Build `numActiveExperts` strictly alternating ping-pong steps across `pingA` and `pongB`. -/
def buildPingPongSteps (pingA pongB : SramSlice) (numActiveExperts : Nat) : List DmaPingPongStep :=
  go 0 numActiveExperts
where
  go (idx : Nat) : Nat → List DmaPingPongStep
    | 0 => []
    | rem + 1 =>
      let isEven := idx % 2 == 0
      let computeSlice := if isEven then pingA else pongB
      let dmaSlice     := if isEven then pongB else pingA
      let waitCh       := idx % 2
      let (nextSlot?, nextCh?) :=
        if rem > 0 then (some (idx + 1), some ((idx + 1) % 2)) else (none, none)
      { stepIdx          := idx
        activeExpertSlot := idx
        waitDmaChannel   := waitCh
        prefetchSlot?    := nextSlot?
        prefetchChannel? := nextCh?
        computeReadSlice := computeSlice
        dmaWriteSlice    := dmaSlice } :: go (idx + 1) rem

/-- Compile-time static VTCM / SRAM planner.
    Fails closed (`none`) if any requested region byte size is 0, `target.tileAlignBytes = 0`,
    `numActiveExperts = 0`, or the guard-band-separated 5-region arena exceeds `target.sramBytes`
    or the 32-bit signed `i32` GEP ceiling (`2^31 - 1`). -/
def planSramArena
    (target : TargetProfile)
    (actBytes dmaSlotBytes stateBytes scratchBytes : Nat)
    (numActiveExperts : Nat) : Option SramArenaPlan :=
  let align := target.tileAlignBytes
  if align == 0 || numActiveExperts == 0 ||
     actBytes == 0 || dmaSlotBytes == 0 || stateBytes == 0 || scratchBytes == 0 then
    none
  else
    let guard      := alignUp (Nat.max target.sramGuardBytes align) align
    let actLen     := alignUp actBytes align
    let dmaLen     := alignUp dmaSlotBytes align
    let stateLen   := alignUp stateBytes align
    let scratchLen := alignUp scratchBytes align
    let off0 := 0
    let off1 := off0 + actLen + guard
    let off2 := off1 + dmaLen + guard
    let off3 := off2 + dmaLen + guard
    let off4 := off3 + stateLen + guard
    let total := off4 + scratchLen
    let i32Max := 2147483647
    if total ≤ target.sramBytes && total ≤ i32Max then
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
        guardBytes          := guard
        totalBytes          := total
        prologueLoadSlice   := sPingA
        prologueChannel     := 0
        numActiveExperts    := numActiveExperts
        pingPongSteps       := buildPingPongSteps sPingA sPongB numActiveExperts
      }
    else
      none

/-- Canonical 8 MiB Hexagon v79/v81 VTCM layout for `Qwen4-35B-A3B`:
    - `1,048,576 B` (`1.00 MiB`): 4-stream Hyper-Connection residual (`B <= 64 x 4 x 2048 x 2 B`)
    - `1,835,008 B` (`1.75 MiB`): DMA ping slot A (`>= 1.594 MiB` `hq4Tile` shared expert & `1.22 MiB` `hq3Had` expert)
    - `1,835,008 B` (`1.75 MiB`): DMA pong slot B
    - `1,114,112 B` (`1.0625 MiB`): Gated DeltaNet recurrent state (`1 MiB`) + `conv1d` ring state (`48 KiB`)
    - `2,555,392 B` (`~2.44 MiB`): QSA block-4 FlashAttention & router scratchpad
    - `4 x 128 B = 512 B`: HVX 128-byte inter-slice guard bands
    - Total = `8,388,608 B` (`8.00 MiB` exact). -/
def planQwen4HexagonVtcm (target : TargetProfile := TargetProfile.sm8750HexagonV79) : Option SramArenaPlan :=
  planSramArena
    target
    1048576  -- 1.00 MiB 4-stream HC residual (B=64)
    1835008  -- 1.75 MiB DMA ping-pong slot A & slot B
    1114112  -- 1.0625 MiB Gated DeltaNet recurrent + conv1d state
    2555392  -- ~2.44 MiB QSA block-4 FlashAttention + router scratch
    9        -- top-8 routed experts + 1 shared expert

end LeanInfer.Planner
