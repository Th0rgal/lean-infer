/-!
# VTCM-fused MoE ping-pong schedule

Two 2 MB user-DMA weight slots inside an 8 MB VTCM, plus a disjoint activation scratch.
For expert `k` the compute side (HVX FWHT, HMX gate/up GEMM, HVX SwiGLU+FWHT, HMX down GEMM,
HVX weighted residual accum) reads `slot(k % 2)` while DMA prefetches expert `k + 1` into
`slot((k + 1) % 2)`. DMA channel `0` owns slot A and channel `1` owns slot B: a step that
computes from a slot waits that slot's channel, and a prefetch submits on the other channel.

This file imports neither `Lean` nor any proof, CPU, Hexagon, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- HVX vector width. Every VTCM base and length in this contract is a multiple of it. -/
def moeHvxAlign : Nat := 128

/-- Byte interval `[base, base + len)`. -/
structure MoeRegion where
  base : Nat
  len : Nat
  deriving Repr, DecidableEq, Inhabited

namespace MoeRegion

def endOff (r : MoeRegion) : Nat :=
  r.base + r.len

/-- Half-open intervals do not overlap. -/
def disjoint (a b : MoeRegion) : Prop :=
  a.endOff ≤ b.base ∨ b.endOff ≤ a.base

/-- 128-byte aligned, non-empty, and ending at or before `limit`. -/
def fits (r : MoeRegion) (limit : Nat) : Prop :=
  0 < r.len ∧ r.base % moeHvxAlign = 0 ∧ r.len % moeHvxAlign = 0 ∧ r.endOff ≤ limit

end MoeRegion

instance (a b : MoeRegion) : Decidable (MoeRegion.disjoint a b) := by
  unfold MoeRegion.disjoint MoeRegion.endOff
  infer_instance

instance (r : MoeRegion) (limit : Nat) : Decidable (MoeRegion.fits r limit) := by
  unfold MoeRegion.fits MoeRegion.endOff
  infer_instance

/-- Static VTCM map for one fused MoE layer. -/
structure MoePingPongConfig where
  /-- Whole on-chip VTCM (`8 * 1024 * 1024`). -/
  vtcmTotalBytes : Nat
  slotABase : Nat
  slotBBase : Nat
  /-- Bytes of one ping-pong weight slot (`2 * 1024 * 1024`). -/
  slotBytes : Nat
  actScratchBase : Nat
  /-- Activations, FWHT/SwiGLU scratch, and router logits. -/
  actScratchBytes : Nat
  numExperts : Nat
  topK : Nat
  maxBatchTokens : Nat
  /-- Packed gate + up + down bytes of one expert. Must fit in one slot and be 128 B aligned. -/
  expertWeightBytes : Nat
  deriving Repr, DecidableEq, Inhabited

namespace MoePingPongConfig

def slotA (cfg : MoePingPongConfig) : MoeRegion :=
  { base := cfg.slotABase, len := cfg.slotBytes }

def slotB (cfg : MoePingPongConfig) : MoeRegion :=
  { base := cfg.slotBBase, len := cfg.slotBytes }

def actScratch (cfg : MoePingPongConfig) : MoeRegion :=
  { base := cfg.actScratchBase, len := cfg.actScratchBytes }

/-- Slot read by expert `k` (`k` even → A, `k` odd → B). -/
def slotOf (cfg : MoePingPongConfig) (k : Nat) : MoeRegion :=
  if k % 2 = 0 then cfg.slotA else cfg.slotB

/-- DMA channel that owns `slotOf cfg k` (`0` for A, `1` for B). -/
def channelOf (k : Nat) : Nat :=
  k % 2

end MoePingPongConfig

/-- `true` iff the three VTCM regions are pairwise disjoint, 128-byte aligned, non-empty, and
    inside `vtcmTotalBytes`, and the MoE shape (`topK`, batch, expert weight) fits the slots. -/
def MoePingPongConfig.valid (cfg : MoePingPongConfig) : Prop :=
  cfg.vtcmTotalBytes = 8 * 1024 * 1024 ∧
  cfg.slotBytes = 2 * 1024 * 1024 ∧
  MoeRegion.fits cfg.slotA cfg.vtcmTotalBytes ∧
  MoeRegion.fits cfg.slotB cfg.vtcmTotalBytes ∧
  MoeRegion.fits cfg.actScratch cfg.vtcmTotalBytes ∧
  MoeRegion.disjoint cfg.slotA cfg.slotB ∧
  MoeRegion.disjoint cfg.slotA cfg.actScratch ∧
  MoeRegion.disjoint cfg.slotB cfg.actScratch ∧
  0 < cfg.numExperts ∧
  1 ≤ cfg.topK ∧
  cfg.topK ≤ cfg.numExperts ∧
  1 ≤ cfg.maxBatchTokens ∧
  cfg.maxBatchTokens ≤ 8 ∧
  0 < cfg.expertWeightBytes ∧
  cfg.expertWeightBytes ≤ cfg.slotBytes ∧
  cfg.expertWeightBytes % moeHvxAlign = 0

instance : DecidablePred MoePingPongConfig.valid := fun cfg => by
  unfold MoePingPongConfig.valid
  infer_instance

/-- One pipeline stage of a single expert. -/
inductive MoeStage where
  | dmaSubmit
  | dmaWait
  | hvxFwht
  | hmxGemmGate
  | hmxGemmUp
  | hvxSwigluFwht
  | hmxGemmDown
  | hvxWeightedAccum
  deriving Repr, DecidableEq, Inhabited, BEq

/-- One scheduled step.
    `compute?` is the expert whose weights are already in `computeSlot` (after `waitChannel`).
    `prefetch?` is the expert DMA'd into `prefetchSlot` on `submitChannel`, or `none` on the
    epilogue (no DMA past `topK - 1`). -/
structure MoeScheduleStep where
  stepIdx : Nat
  compute? : Option Nat
  computeSlot : MoeRegion
  waitChannel : Nat
  prefetch? : Option Nat
  prefetchSlot : MoeRegion
  submitChannel : Nat
  stages : List MoeStage
  deriving Repr, DecidableEq, Inhabited

namespace MoeScheduleStep

/-- Prologue: DMA expert 0 into slot A on channel 0. Nothing is computed. -/
def prologue (cfg : MoePingPongConfig) (expert0 : Nat) : MoeScheduleStep :=
  { stepIdx := 0
    compute? := none
    computeSlot := cfg.slotA
    waitChannel := 0
    prefetch? := some expert0
    prefetchSlot := cfg.slotA
    submitChannel := 0
    stages := [.dmaSubmit] }

/-- Steady step `k` (`k + 1 < topK`): wait for expert `k`, prefetch expert `k + 1` into the other
    slot, then run the fused compute on expert `k`. -/
def steady (cfg : MoePingPongConfig) (k expertK expertNext : Nat) : MoeScheduleStep :=
  { stepIdx := k + 1
    compute? := some expertK
    computeSlot := cfg.slotOf k
    waitChannel := MoePingPongConfig.channelOf k
    prefetch? := some expertNext
    prefetchSlot := cfg.slotOf (k + 1)
    submitChannel := MoePingPongConfig.channelOf (k + 1)
    stages := [.dmaWait, .dmaSubmit, .hvxFwht, .hmxGemmGate, .hmxGemmUp, .hvxSwigluFwht,
      .hmxGemmDown, .hvxWeightedAccum] }

/-- Epilogue: wait for the last expert and compute it. No further DMA. -/
def epilogue (cfg : MoePingPongConfig) (k expertK : Nat) : MoeScheduleStep :=
  { stepIdx := k + 1
    compute? := some expertK
    computeSlot := cfg.slotOf k
    waitChannel := MoePingPongConfig.channelOf k
    prefetch? := none
    prefetchSlot := cfg.slotOf (k + 1)
    submitChannel := MoePingPongConfig.channelOf (k + 1)
    stages := [.dmaWait, .hvxFwht, .hmxGemmGate, .hmxGemmUp, .hvxSwigluFwht, .hmxGemmDown,
      .hvxWeightedAccum] }

end MoeScheduleStep

/-- `true` iff no expert id is repeated. A duplicate would DMA one expert over another
    while the schedule still claims each listed id is computed once. -/
def expertIdsDistinct (expertIds : List Nat) : Bool :=
  expertIds.eraseDups.length == expertIds.length

/-- Build the ping-pong schedule for `expertIds`.
    Returns `none` unless `cfg` is valid, `expertIds` has length `topK`, every id is `< numExperts`,
    and the ids are pairwise distinct (`expertIdsDistinct`).
    The result is prologue DMA of expert 0, then steady DMA(`k+1`)+compute(`k`) for `k < topK - 1`,
    then epilogue compute(`topK - 1`) with no DMA past the last expert. -/
def buildMoePingPongSchedule (cfg : MoePingPongConfig) (expertIds : List Nat) :
    Option (List MoeScheduleStep) :=
  if decide cfg.valid && expertIds.length == cfg.topK &&
      expertIds.all (fun e => decide (e < cfg.numExperts)) &&
      expertIdsDistinct expertIds then
    match expertIds with
    | [] => none
    | e0 :: _ =>
      some (MoeScheduleStep.prologue cfg e0 :: go cfg 0 expertIds)
  else
    none
where
  go (cfg : MoePingPongConfig) (k : Nat) : List Nat → List MoeScheduleStep
    | [] => []
    | [eLast] => [MoeScheduleStep.epilogue cfg k eLast]
    | e :: eNext :: more =>
      MoeScheduleStep.steady cfg k e eNext :: go cfg (k + 1) (eNext :: more)

end LeanInfer.Contracts
