namespace LeanInfer.Contracts

/-- Force paging only for nonempty banks whose members all satisfy the supplied
    classifier. Membership and tensor roles come from the validated manifest. -/
def expertOnlyBank {α : Type} (tensors : List α) (member routed : α → Bool) : Bool :=
  tensors.any member && tensors.all fun t => !member t || routed t

/-- Return the new resident payload charge in MiB, or page this bank.
The charge is in whole MiB. An explicit cap requires a live memory sample. -/
def admitBank? (usedMiB charge : Nat) (available limit : Option Nat) : Option Nat :=
  let total := usedMiB + charge
  match available with
  | none => if limit.isSome then none else some total
  | some free =>
    if free < charge + 2568 then none
    else if limit.any (· < total) then none else some total

/-- Round each bank up independently before checking its admission. -/
def preloadTotal? (usedMiB bytes : Nat) (available limit : Option Nat) : Option Nat :=
  admitBank? usedMiB ((bytes + 1048575) / 1048576) available limit

/-- Reserve cache bytes only after whole-bank charges. Never speculate about
    missing headroom. Restrict the result to the native UInt64 interface. -/
def expertBudgetMiB (used request : Nat) (available limit : Option Nat) : Nat :=
  match available, limit with
  | some free, some cap => min (min request (cap - used)) (min (free - 2568) (2^44 - 1))
  | _, _ => 0

end LeanInfer.Contracts
