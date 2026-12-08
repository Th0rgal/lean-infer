namespace LeanInfer.Lint

/-- Parse `path, N lines` entries from `TRUSTED.md`. -/
def parseTrustedManifest (content : String) : List (String × Nat) :=
  content.splitOn "\n" |>.filterMap fun rawLine =>
    let trimmedChars := rawLine.trimAscii.toString.toList.reverse.dropWhile (fun c => c == '\\' || c == ' ' || c == '\t' || c == '\r')
    let line := String.ofList trimmedChars.reverse
    if line.startsWith "`" then
      match (line.drop 1).toString.splitOn "`, " with
      | [relPath, rest] =>
        match rest.splitOn " " with
        | numStr :: "lines" :: _ =>
          match numStr.toNat? with
          | some n => some (relPath, n)
          | none => none
        | _ => none
      | _ => none
    else
      none

def countFileLines (txt : String) : Nat :=
  if txt.isEmpty then 0
  else
    let parts := txt.splitOn "\n"
    if txt.endsWith "\n" then parts.length - 1 else parts.length

private def containsSubstr (haystack needle : String) : Bool :=
  (haystack.splitOn needle).length > 1

/-- Check one `.lean` source file for forbidden axioms/tactics (`sorry`, `admit`, `sorryAx`,
    `native_decide`, `ofReduceBool`, `trustCompiler`). Strips single-line `--` comments and
    skips string-literal definitions inside `TrustedGate.lean` itself. -/
def checkLeanHygiene (relPath content : String) : List String :=
  if relPath == "LeanInfer/Lint/TrustedGate.lean" then
    []
  else
    let codeLines := content.splitOn "\n" |>.map fun l =>
      match l.splitOn "--" with
      | code :: _ => code
      | [] => ""
    let joined := String.intercalate "\n" codeLines
    let forbidden := [
      ("sorryAx", "forbidden sorryAx reference"),
      ("by sorry", "forbidden sorry tactic"),
      (":= sorry", "forbidden sorry term"),
      ("admit", "forbidden admit tactic"),
      ("native_decide", "forbidden native_decide (Lean.ofReduceBool TCB)"),
      ("ofReduceBool", "forbidden Lean.ofReduceBool"),
      ("trustCompiler", "forbidden Lean.trustCompiler")
    ]
    forbidden.filterMap fun (tok, msg) =>
      if containsSubstr joined tok then
        some s!"{relPath}: {msg} (`{tok}`)"
      else
        none

/-- Check Core `LeanInfer/` layering: default target modules must never import `Lean`,
    `LeanInfer.Proofs`, `LeanInfer.Hexagon`, `LeanInfer.Cpu`, `LeanInfer.Metal`, or `LeanInfer.Cuda`. -/
def checkCoreLayering (relPath content : String) : List String :=
  let isCore :=
    relPath == "LeanInfer.lean" ||
    relPath == "LeanInfer/Spec.lean" ||
    relPath.startsWith "LeanInfer/IR/" ||
    relPath.startsWith "LeanInfer/Targets/" ||
    relPath.startsWith "LeanInfer/Planner/" ||
    relPath.startsWith "LeanInfer/Models/" ||
    relPath.startsWith "LeanInfer/Lint/" ||
    relPath.startsWith "LeanInfer/Driver/"
  if !isCore then
    []
  else
    content.splitOn "\n" |>.filterMap fun raw =>
      let line := raw.trimAscii.toString
      if line == "import Lean" || line.startsWith "import Lean." ||
         line.startsWith "import LeanInfer.Proofs" ||
         line.startsWith "import LeanInferProofs" ||
         line.startsWith "import LeanInfer.Hexagon" ||
         line.startsWith "import LeanInferHexagon" ||
         line.startsWith "import LeanInfer.Cpu" ||
         line.startsWith "import LeanInferCpu" ||
         line.startsWith "import LeanInfer.Metal" ||
         line.startsWith "import LeanInfer.Cuda" then
        some s!"{relPath}: Core layering violation (`{line}`)"
      else
        none

private partial def collectFilesRec (root : System.FilePath) (relPrefix : String) : IO (List String) := do
  let entries ← root.readDir
  let mut acc : List String := []
  for e in entries do
    let name := e.fileName
    if name == ".git" || name == ".lake" || name == "build" then
      continue
    let rel := if relPrefix.isEmpty then name else s!"{relPrefix}/{name}"
    if ← e.path.isDir then
      let sub ← collectFilesRec e.path rel
      acc := acc ++ sub
    else
      acc := acc ++ [rel]
  return acc

/-- Execute all mechanical `TRUSTED.md`, hygiene, and layering gates on `repoRoot`. -/
def runLintGates (repoRoot : System.FilePath := ".") : IO (List String) := do
  let trustedPath := repoRoot / "TRUSTED.md"
  if !(← trustedPath.pathExists) then
    return ["Missing TRUSTED.md manifest"]
  let trustedTxt ← IO.FS.readFile trustedPath
  let manifest := parseTrustedManifest trustedTxt
  let allFiles ← collectFilesRec repoRoot ""
  let mut errors : List String := []

  -- 1. Every C/header file under `c/` must be listed in TRUSTED.md with exact line count
  for rel in allFiles do
    if rel.startsWith "c/" && (rel.endsWith ".c" || rel.endsWith ".h") then
      match manifest.find? (fun (p, _) => p == rel) with
      | none =>
        errors := errors ++ [s!"{rel}: unlisted C/FFI TCB file (must appear in TRUSTED.md)"]
      | some (_, expectedLines) =>
        let txt ← IO.FS.readFile (repoRoot / rel)
        let actualLines := countFileLines txt
        if actualLines != expectedLines then
          errors := errors ++ [s!"{rel}: line-lock mismatch (TRUSTED.md says {expectedLines}, actual {actualLines})"]

  -- 2. Every file listed in TRUSTED.md must exist with exact line count
  for (rel, expectedLines) in manifest do
    let full := repoRoot / rel
    if !(← full.pathExists) then
      errors := errors ++ [s!"TRUSTED.md references missing file `{rel}`"]
    else
      let txt ← IO.FS.readFile full
      let actualLines := countFileLines txt
      if actualLines != expectedLines then
        errors := errors ++ [s!"TRUSTED.md entry `{rel}` mismatch (expected {expectedLines}, actual {actualLines})"]

  -- 3. Every `.lean` file must pass hygiene and Core layering
  for rel in allFiles do
    if rel.endsWith ".lean" then
      let txt ← IO.FS.readFile (repoRoot / rel)
      errors := errors ++ checkLeanHygiene rel txt
      errors := errors ++ checkCoreLayering rel txt

  return errors

end LeanInfer.Lint
