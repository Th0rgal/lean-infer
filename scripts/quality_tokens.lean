import LeanInfer.Host.Tokenizer

/-- Export the exact prefix consumed by linfer-serve, without BOS, chat or special tokens. -/
def main (args : List String) : IO Unit := do
  let [model, text, count, output] := args
    | throw (IO.userError "usage: quality_tokens.lean TOKENIZER TEXT COUNT OUTPUT")
  let some n := count.toNat? | throw (IO.userError "invalid token count")
  let tok ← LeanInfer.Host.loadQwen4Tokenizer model
  let ids := LeanInfer.Host.encodeSegment tok (← IO.FS.readFile text) false
  if n < 2 || n > ids.size then
    throw (IO.userError s!"need 2..{ids.size} tokens")
  let mut out := ByteArray.emptyWithCapacity (n * 4)
  for id in ids[:n] do
    for shift in [0:4] do
      out := out.push (id >>> (8 * shift).toUInt32).toUInt8
  IO.FS.writeBinFile output out
