/-!
Optional single-writer aggregate of successful host wall-clock spans.
The caller supplies internal operation names, never request text or token IDs.
-/
namespace LeanInfer.Host

structure OpTiming where
  name    : String
  calls   : Nat := 0
  rows    : Nat := 0
  totalNs : Nat := 0
  maxNs   : Nat := 0
  deriving Inhabited

structure OpTotals where
  buckets : Array (List OpTiming) := Array.replicate 4096 []
  size    : Nat := 0
  dropped : Nat := 0

namespace OpTotals

private def limit : Nat := 2^63 - 1

private def dropSpan (s : OpTotals) : OpTotals :=
  { s with dropped := min limit (s.dropped + 1) }

/-- Keep an existing key even when the table is full. Reject labels outside
    the runtime's ASCII vocabulary so serialization needs no JSON escapes. -/
def add (s : OpTotals) (key : String) (rows ns : Nat) : OpTotals := Id.run do
  if key.isEmpty || key.utf8ByteSize > 96 || s.buckets.isEmpty then return s.dropSpan
  let i := (hash key).toNat % s.buckets.size
  let bucket := s.buckets[i]!
  let found := bucket.find? (·.name == key)
  if found.isNone && (s.size >= 4096 ||
      !key.toList.all (fun c => c.isAlphanum || c == '.' || c == '_')) then
    return s.dropSpan
  let old := found.getD { name := key }
  if old.calls >= limit || old.rows + rows > limit || old.totalNs + ns > limit then
    return s.dropSpan
  let row : OpTiming := { name := key, calls := old.calls + 1, rows := old.rows + rows,
                          totalNs := old.totalNs + ns, maxNs := max old.maxNs ns }
  let rest := if found.isSome then bucket.filter (·.name != key) else bucket
  return { s with buckets := s.buckets.set! i (row :: rest),
                  size := if found.isSome then s.size else s.size + 1 }

def entries (s : OpTotals) : List OpTiming := s.buckets.toList.flatten

def toJson (s : OpTotals) : String :=
  let rows := s.entries.map fun r =>
    "{\"name\":\"" ++ r.name ++ "\",\"calls\":" ++ toString r.calls ++
    ",\"rows\":" ++ toString r.rows ++ ",\"total_ns\":" ++ toString r.totalNs ++
    ",\"max_ns\":" ++ toString r.maxNs ++ "}"
  "{\"schema\":\"linfer-op-profile-v1\",\"clock\":\"host_monotonic_ns\",\"inclusive\":true," ++
    "\"dropped\":" ++ toString s.dropped ++ ",\"operations\":[" ++ String.intercalate "," rows ++ "]}"

end OpTotals

structure OpProfile where
  totals : IO.Ref OpTotals
  phase : String := "forward"

namespace OpProfile

def create : BaseIO OpProfile := do
  return { totals := ← IO.mkRef ({} : OpTotals) }

def finish (p : OpProfile) (start rows : Nat) (kind name : String) : BaseIO Unit := do
  let stop ← IO.monoNanosNow
  let key := p.phase ++ "." ++ kind ++ (if name.isEmpty then "" else "." ++ name)
  p.totals.modify fun totals => totals.add key rows (stop - start)

/-- Write one aggregate after the last operation, preserving any prior receipt. -/
def writeNew (p : OpProfile) (path : System.FilePath) : IO Unit := do
  let snapshot ← p.totals.get
  IO.FS.withFile path .writeNew fun file => do
    file.putStrLn snapshot.toJson
    file.flush

end OpProfile
end LeanInfer.Host
