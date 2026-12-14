import LeanInfer.Host.Tokenizer

open LeanInfer.Host

/-- Mirror Serve.dispatchServe's reasoning-off chat branch on the exact benchmark body. -/
def main (args : List String) : IO Unit := do
  let [tokenizer, bodyPath, output] := args
    | throw (IO.userError "usage: bench_tokens.lean TOKENIZER BODY OUTPUT")
  let body ← IO.FS.readFile bodyPath
  let [message] := parseChatMessagesJson body
    | throw (IO.userError "expected one message")
  if message.role != "user" || message.content.isEmpty then
    throw (IO.userError "expected one user prompt")
  let tok ← loadQwen4Tokenizer tokenizer
  let ids := encodeChatMessages tok [message] true "off"
  let mut bytes := ByteArray.emptyWithCapacity (ids.size * 4)
  for id in ids do
    for shift in [0:4] do
      bytes := bytes.push (id >>> (8 * shift).toUInt32).toUInt8
  IO.FS.withFile output .writeNew fun file => do
    file.write bytes
    file.flush
