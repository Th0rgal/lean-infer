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
  let unquoted := (clean.toList.foldl (fun (st : Bool × List Char) c =>
      let (inQuote, out) := st
      if c == '«' || c == '»' then (c == '«', ' ' :: out)
      else if inQuote && !isIdentChar c then (inQuote, '_' :: out)
      else (inQuote, c :: out)) (false, [])).2.reverse
  loop unquoted [] []

/-- The single module allowed to declare `@[extern]` FFI bindings. It must be line- and
    FNV-locked in `TRUSTED.md` (the structural checks of `checkFfiBindings` read raw source and are
    not a complete parser, so the lock is what pins the exact binding text). -/
def ffiBindingModule : String := "LeanInfer/Host/OdirectFfi.lean"

/-- The trusted C file that must define exactly the symbols bound by `ffiBindingModule`. -/
def ffiShimFile : String := "c/linfer_host_shim.c"

/-- Imported module names of comment- and string-stripped Lean source. -/
def parseImports (clean : String) : List String :=
  (clean.splitOn "\n").filterMap fun l =>
    match (l.splitOn " ").filter (!·.isEmpty) with
    | ["import", m] => some m
    | _ => none

/-- The only modules allowed to define `elab` commands (the axiom-audit commands). They must be
    line- and FNV-locked in `TRUSTED.md`, since they implement the audit itself. -/
def auditElabModules : List String :=
  ["LeanInfer/Proofs/AuditCore.lean", "LeanInfer/Proofs/AxiomAudit.lean"]

/-- Check one `.lean` source file for forbidden axioms, FFI smuggling, `#eval`, `unsafe`, and `sorry`.
    `extern` is allowed only in `ffiBindingModule` (checked separately by `checkFfiBindings`), and
    `elab` only in `auditElabModules`; all other metaprogramming that runs code at elaboration time
    (`run_cmd`, `macro`, `syntax`, `initialize`, `evalConst`, …) is banned everywhere.
    Zero self-exemptions: string literals in `TrustedGate.lean` are stripped by `stripLeanCommentsAndStrings`. -/
def checkLeanHygiene (relPath content : String) : List String :=
  let clean := stripLeanCommentsAndStrings content
  let toks := tokenizeCleanLean clean
  let toks := if relPath == ffiBindingModule then toks.filter (· != "extern") else toks
  let toks := if auditElabModules.contains relPath then toks.filter (· != "elab") else toks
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
    ("trustCompiler", "forbidden Lean.trustCompiler"),
    ("native", "forbidden native-evaluation option (`decide +native` / `native := true`, Lean.ofReduceBool TCB)"),
    ("bv_decide", "forbidden bv_decide (Lean.ofReduceBool TCB)"),
    ("skipKernelTC", "forbidden debug.skipKernelTC (bypasses the kernel)"),
    ("run_cmd", "forbidden elaboration-time code execution (`run_cmd`)"),
    ("run_elab", "forbidden elaboration-time code execution (`run_elab`)"),
    ("run_meta", "forbidden elaboration-time code execution (`run_meta`)"),
    ("elab", "forbidden custom elaborator (`elab`; allowed only in the locked audit modules)"),
    ("elab_rules", "forbidden custom elaborator (`elab_rules`)"),
    ("macro", "forbidden user macro (`macro`)"),
    ("macro_rules", "forbidden user macro (`macro_rules`)"),
    ("syntax", "forbidden user syntax extension (`syntax`)"),
    ("initialize", "forbidden module initializer (`initialize`)"),
    ("builtin_initialize", "forbidden module initializer (`builtin_initialize`)"),
    ("runParserCategory", "forbidden elaboration-time parsing (`runParserCategory`)"),
    ("evalExpr", "forbidden elaboration-time evaluation (`evalExpr`)"),
    ("evalConst", "forbidden elaboration-time evaluation (`evalConst`)"),
    ("addDecl", "forbidden direct environment extension (`addDecl`)"),
    ("addAndCompile", "forbidden direct environment extension (`addAndCompile`)"),
    ("by_elab", "forbidden term elaborator (`by_elab`)"),
    ("simproc", "forbidden user simproc (`simproc`)"),
    ("simproc_decl", "forbidden user simproc (`simproc_decl`)"),
    ("dsimproc", "forbidden user simproc (`dsimproc`)"),
    ("dsimproc_decl", "forbidden user simproc (`dsimproc_decl`)")
  ]
  let leanImport :=
    if auditElabModules.contains relPath then []
    else if (parseImports clean).any (fun m => m == "Lean" || m.startsWith "Lean.") then
      [s!"{relPath}: `import Lean` is allowed only in the axiom-audit modules"]
    else []
  leanImport ++ forbiddenTokens.filterMap fun (badTok, msg) =>
    if toks.contains badTok then
      some s!"{relPath}: {msg} (`{badTok}`)"
    else
      none

/-- Symbols named by `@[extern "sym"]` attributes in raw Lean source (string literals intact). -/
def leanExternSymbols (content : String) : List String :=
  ((content.splitOn "@[extern \"").drop 1).filterMap fun part =>
    match part.splitOn "\"]" with
    | sym :: _ :: _ => some sym
    | _ => none

/-- Symbols defined by `LEAN_EXPORT lean_obj_res sym(` lines of a C shim. -/
def cExportSymbols (content : String) : List String :=
  ((content.splitOn "\nLEAN_EXPORT lean_obj_res ").drop 1).filterMap fun part =>
    match part.splitOn "(" with
    | sym :: _ :: _ => some sym
    | _ => none

/-- `(symbol, arity)` of each `@[extern "sym"] opaque name binders : IO T` declaration: the number of
    binder names before ` : IO` (Lean v4.36 passes no world argument to `IO` externs). -/
def leanExternArities (content : String) : List (String × Nat) :=
  ((content.splitOn "@[extern \"").drop 1).filterMap fun part =>
    match part.splitOn "\"]" with
    | sym :: rest :: _ =>
      let decl := ((rest.splitOn " : IO").headD "")
      let groups := (decl.splitOn "(").drop 1
      some (sym, groups.foldl (fun n g =>
        n + (((g.splitOn ":").headD "").splitOn " " |>.filter (!·.isEmpty)).length) 0)
    | _ => none

/-- `(symbol, arity)` of each `LEAN_EXPORT lean_obj_res sym(params)` definition of a C shim. -/
def cExportArities (content : String) : List (String × Nat) :=
  ((content.splitOn "\nLEAN_EXPORT lean_obj_res ").drop 1).filterMap fun part =>
    match part.splitOn "(" with
    | sym :: rest :: _ =>
      let params := ((rest.splitOn ")").headD "").trimAscii.toString
      some (sym, if params.isEmpty || params == "void" then 0 else (params.splitOn ",").length)
    | _ => none

/-- FFI gate: every `extern` token of `ffiBindingModule` is an `@[extern "sym"]` attribute, no
    symbol is bound twice, the bound symbols are exactly the shim's exports, and each C export takes
    exactly as many parameters as its Lean binding has binders. -/
def checkFfiBindings (leanSrc cSrc : String) : List String :=
  let syms := leanExternSymbols leanSrc
  let exports := cExportSymbols cSrc
  let toks := tokenizeCleanLean (stripLeanCommentsAndStrings leanSrc)
  let externToks := (toks.filter (· == "extern")).length
  (if externToks != syms.length then
    [s!"{ffiBindingModule}: {externToks} `extern` tokens but {syms.length} `@[extern \"sym\"]` attributes"]
  else []) ++
  (if syms.eraseDups.length != syms.length then
    [s!"{ffiBindingModule}: duplicate extern symbol"] else []) ++
  (syms.filter (!exports.contains ·)).map (fun x =>
    s!"{ffiBindingModule}: extern `{x}` is not exported by {ffiShimFile}") ++
  (exports.filter (!syms.contains ·)).map (fun x =>
    s!"{ffiShimFile}: export `{x}` is not bound in {ffiBindingModule}") ++
  (leanExternArities leanSrc).filterMap (fun (x, n) =>
    match (cExportArities cSrc).lookup x with
    | some m => if m != n then
        some s!"{ffiShimFile}: `{x}` takes {m} C parameters but its Lean binding has {n}" else none
    | none => none)

/-- Module name of a repo-relative `.lean` path (`LeanInfer/Pack/X.lean` ↦ `LeanInfer.Pack.X`). -/
def modNameOfPath (rel : String) : String :=
  (String.ofList (rel.toList.take (rel.length - 5))).replace "/" "."

/-- Transitive import closure of `roots` within the repository import graph (fuel-bounded). -/
def importClosure (graph : List (String × List String)) (roots : List String) : List String :=
  let rec go : Nat → List String → List String → List String
    | 0, _, seen => seen
    | _ + 1, [], seen => seen
    | fuel + 1, m :: rest, seen =>
      if seen.contains m then go fuel rest seen
      else go fuel (((graph.lookup m).getD []) ++ rest) (m :: seen)
  go (graph.foldl (fun n (_, is) => n + is.length + 1) (roots.length + 1)) roots []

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
           modName.startsWith "LeanInfer.Cuda" || modName == "LeanInferCuda" ||
           modName.startsWith "LeanInfer.Host" || modName == "LeanInferHost" ||
           modName.startsWith "LeanSys" then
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

  -- 3b. The only FFI bindings are those of `ffiBindingModule`, matching the shim's exports exactly
  for m in auditElabModules do
    if !(manifest.any (·.relPath == m)) then
      errors := errors ++ [s!"{m}: axiom-audit module must be locked in TRUSTED.md"]
  if !(manifest.any (·.relPath == ffiBindingModule)) then
    errors := errors ++ [s!"{ffiBindingModule}: FFI binding module must be locked in TRUSTED.md"]
  if (← (repoRoot / ffiBindingModule).pathExists) && (← (repoRoot / ffiShimFile).pathExists) then
    errors := errors ++ checkFfiBindings (← IO.FS.readFile (repoRoot / ffiBindingModule))
      (← IO.FS.readFile (repoRoot / ffiShimFile))
  else
    errors := errors ++ [s!"missing {ffiBindingModule} or {ffiShimFile}"]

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

  -- 5. Every `LeanInfer` module must lie in the import closure of an audit root
  let mut importsOf : List (String × List String) := []
  for rel in allFiles do
    if rel.endsWith ".lean" && (!rel.contains '/' || rel.startsWith "LeanInfer/") then
      let txt := stripLeanCommentsAndStrings (← IO.FS.readFile (repoRoot / rel))
      importsOf := (modNameOfPath rel, parseImports txt) :: importsOf
  let auditRoots := ["LeanInferProofs", "LeanInfer.Audit.Driver", "LeanInfer.Audit.Cpu",
    "LeanInfer.Audit.Hexagon", "LeanInfer.Audit.Packer", "LeanInfer.Audit.Host"]
  for r in auditRoots do
    match importsOf.lookup r with
    | none => errors := errors ++ [s!"missing axiom-audit root {r}"]
    | some _ =>
      if r != "LeanInferProofs" then
        let rel := (r.replace "." "/") ++ ".lean"
        let txt := stripLeanCommentsAndStrings (← IO.FS.readFile (repoRoot / rel))
        let ls := txt.splitOn "\n" |>.map (fun l => (l.splitOn " ").filter (!·.isEmpty))
        if !(ls.any (fun ws => ws == ["#verify_lean_infer_axioms_closure"])) then
          errors := errors ++ [s!"{rel} does not run #verify_lean_infer_axioms_closure"]
  let audited := importClosure importsOf auditRoots
  for (m, _) in importsOf do
    if m.startsWith "LeanInfer." && !m.startsWith "LeanInfer.Audit." &&
        !audited.contains m then
      errors := errors ++ [s!"{m}: module outside every axiom-audit root (LeanInferProofs, LeanInfer.Audit.*)"]

  return errors

end LeanInfer.Lint
