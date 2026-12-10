namespace LeanInfer.Lint

/-- Deterministic 64-bit FNV-1a content digest formatted as 16 lowercase hex digits
    so `TRUSTED.md` locks exact byte contents of every TCB file (not merely line counts). -/
def fnv1a64 (s : String) : UInt64 :=
  let prime : UInt64 := 1099511628211
  let offset : UInt64 := 14695981039346656037
  s.toUTF8.foldl (fun h b => (h ^^^ b.toUInt64) * prime) offset

private def hexNib (n : Nat) : Char :=
  match n with
  | 0 => '0' | 1 => '1' | 2 => '2' | 3 => '3' | 4 => '4'
  | 5 => '5' | 6 => '6' | 7 => '7' | 8 => '8' | 9 => '9'
  | 10 => 'a' | 11 => 'b' | 12 => 'c' | 13 => 'd' | 14 => 'e'
  | _ => 'f'

def ppHex64 (u : UInt64) : String :=
  let rec go : Nat → UInt64 → List Char → List Char
    | 0, _, acc => acc
    | k + 1, v, acc => go k (v >>> 4) (hexNib (v &&& 15).toNat :: acc)
  "0x" ++ String.ofList (go 16 u [])

structure TrustedEntry where
  relPath   : String
  lineCount : Nat
  fnvHex    : String
  deriving Repr, DecidableEq, Inhabited

/-- Parse `` `path`, N lines, fnv1a64=0x... `` entries from `TRUSTED.md`. -/
def parseTrustedManifest (content : String) : List TrustedEntry :=
  content.splitOn "\n" |>.filterMap fun rawLine =>
    let trimmedChars := rawLine.trimAscii.toString.toList.reverse.dropWhile
      (fun c => c == '\\' || c == ' ' || c == '\t' || c == '\r')
    let line := String.ofList trimmedChars.reverse
    if line.startsWith "`" then
      match (line.drop 1).toString.splitOn "`, " with
      | [relPath, rest] =>
        match rest.splitOn ", fnv1a64=" with
        | [linesPart, hashPart] =>
          match linesPart.splitOn " " with
          | numStr :: "lines" :: _ =>
            match numStr.toNat? with
            | some n =>
              some { relPath := relPath, lineCount := n, fnvHex := hashPart.trimAscii.toString }
            | none => none
          | _ => none
        | _ => none
      | _ => none
    else
      none

def countFileLines (txt : String) : Nat :=
  if txt.isEmpty then 0
  else
    let parts := txt.splitOn "\n"
    if txt.endsWith "\n" then parts.length - 1 else parts.length

/-- Lexer pass stripping Lean `--` line comments, arbitrarily nested `/- ... -/` block comments,
    and `"..."` string/char literals (replacing them with spaces while preserving newlines).
    Eliminates comment-hiding bypasses and removes the need for any self-exemption in `TrustedGate`. -/
def stripLeanCommentsAndStrings (src : String) : String :=
  let chars := src.toList
  go (chars.length + 1) chars 0 false []
where
  go : Nat → List Char → Nat → Bool → List Char → String
    | 0, _, _, _, acc => String.ofList acc.reverse
    | _ + 1, [], _, _, acc => String.ofList acc.reverse
    | fuel + 1, c :: cs, blockDepth, inStr, acc =>
      if inStr then
        if c == '\\' then
          match cs with
          | _ :: cs2 => go fuel cs2 blockDepth true (' ' :: ' ' :: acc)
          | [] => String.ofList (' ' :: acc).reverse
        else if c == '"' then
          go fuel cs blockDepth false (' ' :: acc)
        else
          go fuel cs blockDepth true ((if c == '\n' then '\n' else ' ') :: acc)
      else if blockDepth > 0 then
        match c, cs with
        | '/', '-' :: cs2 => go fuel cs2 (blockDepth + 1) false (' ' :: ' ' :: acc)
        | '-', '/' :: cs2 => go fuel cs2 (blockDepth - 1) false (' ' :: ' ' :: acc)
        | '\n', _         => go fuel cs blockDepth false ('\n' :: acc)
        | _, _            => go fuel cs blockDepth false (' ' :: acc)
      else
        match c, cs with
        | '-', '-' :: cs2 =>
          let rem := cs2.dropWhile (· != '\n')
          go fuel rem 0 false (' ' :: acc)
        | '/', '-' :: cs2 =>
          go fuel cs2 1 false (' ' :: ' ' :: acc)
        | '"', _ =>
          go fuel cs 0 true (' ' :: acc)
        | '\'', '\\' :: _ :: '\'' :: cs2 =>
          go fuel cs2 0 false (' ' :: acc)
        | '\'', _ :: '\'' :: cs2 =>
          go fuel cs2 0 false (' ' :: acc)
        | _, _ =>
          go fuel cs 0 false (c :: acc)

private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '\'' || c == '#'

/-- Extract identifier/directive tokens from comment- and string-stripped Lean code. -/
def tokenizeCleanLean (clean : String) : List String :=
  let rec loop : List Char → List Char → List String → List String
    | [], cur, acc =>
      let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
      acc'.reverse
    | c :: cs, cur, acc =>
      if isIdentChar c then
        loop cs (c :: cur) acc
      else
        let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
        loop cs [] acc'
  loop clean.toList [] []

/-- Check one `.lean` source file for forbidden axioms, FFI smuggling, `#eval`, `unsafe`, and `sorry`.
    Zero self-exemptions: string literals in `TrustedGate.lean` are stripped by `stripLeanCommentsAndStrings`. -/
def checkLeanHygiene (relPath content : String) : List String :=
  let clean := stripLeanCommentsAndStrings content
  let toks := tokenizeCleanLean clean
  let forbiddenTokens : List (String × String) := [
    ("sorry", "forbidden sorry proof hole"),
    ("sorryAx", "forbidden sorryAx axiom"),
    ("admit", "forbidden admit tactic"),
    ("axiom", "forbidden user-declared axiom"),
    ("#eval", "forbidden compile-time #eval execution"),
    ("extern", "unlisted @[extern] FFI declaration"),
    ("implemented_by", "forbidden @[implemented_by] override"),
    ("unsafe", "unlisted unsafe declaration"),
    ("native_decide", "forbidden native_decide (Lean.ofReduceBool TCB)"),
    ("ofReduceBool", "forbidden Lean.ofReduceBool"),
    ("ofReduceNat", "forbidden Lean.ofReduceNat"),
    ("trustCompiler", "forbidden Lean.trustCompiler")
  ]
  let squashed := String.ofList (clean.toList.filter (fun c => !c.isWhitespace))
  let nat := "nat" ++ "ive"
  let plusHit := ((squashed.splitOn ("+" ++ nat)).drop 1).any fun rest =>
    match rest.toList.head? with
    | some c => !isIdentChar c
    | none => true
  let assignHit := ((squashed.splitOn (nat ++ ":=")).dropLast).any fun before =>
    match before.toList.getLast? with
    | some c => !isIdentChar c
    | none => true
  let nativeOpt :=
    if plusHit || assignHit then
      [relPath ++ ": forbidden native-evaluation decide option (Lean.ofReduceBool TCB)"]
    else []
  (forbiddenTokens.filterMap fun (badTok, msg) =>
    if toks.contains badTok then
      some s!"{relPath}: {msg} (`{badTok}`)"
    else
      none) ++ nativeOpt

/-- Whitespace-normalized Core `LeanInfer/` import layering check. -/
def checkCoreLayering (relPath content : String) : List String :=
  let isCore :=
    relPath == "LeanInfer.lean" ||
    relPath == "LeanInfer/Spec.lean" ||
    relPath.startsWith "LeanInfer/Contracts/" ||
    relPath.startsWith "LeanInfer/Pack/" ||
    relPath.startsWith "LeanInfer/IR/" ||
    relPath.startsWith "LeanInfer/Targets/" ||
    relPath.startsWith "LeanInfer/Planner/" ||
    relPath.startsWith "LeanInfer/Models/" ||
    relPath.startsWith "LeanInfer/Lint/" ||
    relPath.startsWith "LeanInfer/Driver/"
  if !isCore then
    []
  else
    let clean := stripLeanCommentsAndStrings content
    clean.splitOn "\n" |>.filterMap fun raw =>
      let words := (raw.splitOn " " |>.flatMap (·.splitOn "\t")).filter (!·.isEmpty)
      let words' := words.dropWhile (fun w => w == "public" || w == "private" || w == "meta")
      match words' with
      | "import" :: modName :: _ =>
        if modName == "Lean" || modName.startsWith "Lean." ||
           modName.startsWith "LeanInfer.Proofs" || modName == "LeanInferProofs" ||
           modName.startsWith "LeanInfer.Hexagon" || modName == "LeanInferHexagon" ||
           modName.startsWith "LeanInfer.Cpu" || modName == "LeanInferCpu" ||
           modName.startsWith "LeanInfer.Metal" || modName == "LeanInferMetal" ||
           modName.startsWith "LeanInfer.Cuda" || modName == "LeanInferCuda" then
          some s!"{relPath}: Core layering violation (`import {modName}`)"
        else
          none
      | _ => none

private def isNativeTcbArtifact (relPath : String) : Bool :=
  relPath.startsWith "c/" ||
  relPath.endsWith ".c" || relPath.endsWith ".h" ||
  relPath.endsWith ".cc" || relPath.endsWith ".cpp" || relPath.endsWith ".hpp" ||
  relPath.endsWith ".S" || relPath.endsWith ".s" ||
  relPath.endsWith ".ll" || relPath.endsWith ".bc" ||
  relPath.endsWith ".o" || relPath.endsWith ".elf" || relPath.endsWith ".skel" ||
  relPath.endsWith ".a" || relPath.endsWith ".so"

private partial def collectFilesRec (root : System.FilePath) (relPrefix : String) : IO (List String) := do
  let entries ← root.readDir
  let mut acc : List String := []
  for e in entries do
    let name := e.fileName
    -- Skip only top-level `.git`, `.lake`, and top-level `build` (never `c/build`!)
    if relPrefix.isEmpty && (name == ".git" || name == ".lake" || name == "build") then
      continue
    let rel := if relPrefix.isEmpty then name else s!"{relPrefix}/{name}"
    if ← e.path.isDir then
      let sub ← collectFilesRec e.path rel
      acc := acc ++ sub
    else
      acc := acc ++ [rel]
  return acc

/-- Execute all mechanical `TRUSTED.md` line+digest, hygiene, and layering gates on `repoRoot`. -/
def runLintGates (repoRoot : System.FilePath := ".") : IO (List String) := do
  let trustedPath := repoRoot / "TRUSTED.md"
  if !(← trustedPath.pathExists) then
    return ["Missing TRUSTED.md manifest"]
  let trustedTxt ← IO.FS.readFile trustedPath
  let manifest := parseTrustedManifest trustedTxt
  let allFiles ← collectFilesRec repoRoot ""
  let mut errors : List String := []

  -- 1. Every file under `c/` (any extension!) or native TCB artifact anywhere must be locked in TRUSTED.md
  for rel in allFiles do
    if isNativeTcbArtifact rel then
      match manifest.find? (fun e => e.relPath == rel) with
      | none =>
        errors := errors ++ [s!"{rel}: unlisted native/C TCB file (must be locked in TRUSTED.md)"]
      | some entry =>
        let txt ← IO.FS.readFile (repoRoot / rel)
        let actualLines := countFileLines txt
        let actualHash := ppHex64 (fnv1a64 txt)
        if actualLines != entry.lineCount then
          errors := errors ++ [s!"{rel}: line-lock mismatch (TRUSTED.md={entry.lineCount}, actual={actualLines})"]
        if actualHash != entry.fnvHex then
          errors := errors ++ [s!"{rel}: content-hash mismatch (TRUSTED.md={entry.fnvHex}, actual={actualHash})"]

  -- 2. Every entry listed in TRUSTED.md must exist with exact line count and FNV-1a-64 digest
  for entry in manifest do
    let full := repoRoot / entry.relPath
    if !(← full.pathExists) then
      errors := errors ++ [s!"TRUSTED.md references missing file `{entry.relPath}`"]
    else
      let txt ← IO.FS.readFile full
      let actualLines := countFileLines txt
      let actualHash := ppHex64 (fnv1a64 txt)
      if actualLines != entry.lineCount || actualHash != entry.fnvHex then
        errors := errors ++ [s!"TRUSTED.md entry `{entry.relPath}` stale (expected {entry.lineCount} lines / {entry.fnvHex}, actual {actualLines} lines / {actualHash})"]

  -- 3. Every `.lean` file must pass comment/string-aware hygiene and Core layering
  for rel in allFiles do
    if rel.endsWith ".lean" then
      let txt ← IO.FS.readFile (repoRoot / rel)
      errors := errors ++ checkLeanHygiene rel txt
      errors := errors ++ checkCoreLayering rel txt

  -- 4. Every proof module must be imported by `LeanInferProofs.lean`, which runs the enumerated audit
  let rootPath := repoRoot / "LeanInferProofs.lean"
  if !(← rootPath.pathExists) then
    errors := errors ++ ["Missing LeanInferProofs.lean (axiom-audit root)"]
  else
    let rootTxt := stripLeanCommentsAndStrings (← IO.FS.readFile rootPath)
    let rootLines := rootTxt.splitOn "\n" |>.map (fun l => (l.splitOn " ").filter (!·.isEmpty))
    if !(rootLines.any (fun ws => ws == ["#verify_lean_infer_axioms_all"])) then
      errors := errors ++ ["LeanInferProofs.lean does not run #verify_lean_infer_axioms_all"]
    for rel in allFiles do
      if rel.startsWith "LeanInfer/Proofs/" && rel.endsWith ".lean" then
        let modName := ((String.ofList (rel.toList.take (rel.length - 5))).replace "/" ".")
        if !(rootLines.any (fun ws => ws == ["import", modName])) then
          errors := errors ++ [s!"{rel}: proof module not imported by LeanInferProofs.lean (escapes the axiom audit)"]

  return errors

end LeanInfer.Lint
