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

/-- Identifier characters. `'#'` is not one: a hash always starts a new directive token
    (`trivial#eval` is `trivial` then `#eval`, never one identifier). -/
private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '\''

/-- Extract identifier/directive tokens from comment- and string-stripped Lean code.
    `'#'` always ends the token in progress and starts a new token, so `#eval` cannot hide
    inside an identifier (`trivial#eval`, `foo#reduce`). -/
def tokenizeCleanLean (clean : String) : List String :=
  let rec loop : List Char → List Char → List String → List String
    | [], cur, acc =>
      let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
      acc'.reverse
    | '#' :: cs, cur, acc =>
      let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
      loop cs ['#'] acc'
    | c :: cs, cur, acc =>
      if isIdentChar c then
        loop cs (c :: cur) acc
      else
        let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
        loop cs [] acc'
  let unquoted := (clean.toList.foldl (fun (st : Bool × List Char) c =>
      let (inQuote, out) := st
      if c == '«' || c == '»' then (c == '«', ' ' :: out)
      else if c == '#' then (inQuote, '#' :: out)
      else if inQuote && !isIdentChar c then (inQuote, '_' :: out)
      else (inQuote, c :: out)) (false, [])).2.reverse
  loop unquoted [] []

/-- The single module allowed to declare `@[extern]` FFI bindings. It must be line- and
    FNV-locked in `TRUSTED.md` (the structural checks of `checkFfiBindings` read raw source and are
    not a complete parser, so the lock is what pins the exact binding text). -/
def ffiBindingModule : String := "LeanInfer/Host/OdirectFfi.lean"

/-- The trusted C file that must define exactly the symbols bound by `ffiBindingModule`. -/
def ffiShimFile : String := "c/linfer_host_shim.c"

/-- Core Lean command keywords that can start the first command after the imports. Lean's header
    grammar only accepts module names after `import`, so the header ends at the first keyword or
    non-identifier token. Only genuine keywords are listed: a non-keyword word after `import` is
    a module name to Lean and is therefore collected as one (the safe direction). -/
def headerEndKeywords : List String :=
  ["namespace", "section", "end", "open", "def", "theorem", "abbrev", "instance", "structure",
   "class", "inductive", "set_option", "universe", "variable", "noncomputable", "private",
   "protected", "partial", "opaque", "axiom", "example", "mutual", "export", "attribute",
   "deriving", "notation", "infix", "infixl", "infixr", "prefix", "postfix", "macro",
   "macro_rules", "syntax", "elab", "elab_rules", "initialize", "builtin_initialize", "local",
   "scoped", "omit", "include", "unsafe", "run_cmd", "run_elab", "run_meta", "declare_syntax_cat",
   "add_decl_doc", "termination_by", "decreasing_by", "where", "in"]

/-- Whitespace-separated words of `s`. Lean 4's `Char.isWhitespace` is `' '`, `'\t'`, `'\n'`
    and `'\r'` (not VT or FF). Each of those is normalized to `' '` so a CR-only or mixed
    break cannot glue two tokens. -/
def wsWords (s : String) : List String :=
  (String.ofList (s.toList.map fun c => if c.isWhitespace then ' ' else c)).splitOn " "
    |>.filter (!·.isEmpty)

private def isModuleNameChar (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '\'' || c == '.' || c == '«' || c == '»' || c == '!' || c == '?'

/-- Imported module names of comment- and string-stripped Lean source: every module of the whole
    whitespace-token header (`prelude`/`module`, then `import`, `public import`, `meta import`,
    `import all`, any number of modules per `import`, arbitrary line breaks). The header ends at
    the first keyword or non-identifier token, exactly where Lean's header parser stops.
    Guillemets are stripped from each collected name (`LeanInfer.Proofs.«AuditCore»` and
    `LeanInfer.«Host».EngramIo` compare as `LeanInfer.Proofs.AuditCore` and `LeanInfer.Host.EngramIo`);
    an empty name or one that starts with `.` after stripping ends the header. -/
def splitHeader (clean : String) : List String × List String :=
  let toks := wsWords clean
  let rec go : List String → Bool → List String → List String × List String
    | [], _, acc => (acc.reverse, [])
    | t :: ts, inImport, acc =>
      if t == "import" then go ts true acc
      else if t == "prelude" || t == "module" then go ts inImport acc
      else if (t == "public" || t == "meta") && ts.head? == some "import" then go ts inImport acc
      else if t == "all" && inImport then go ts true acc
      else if inImport && !headerEndKeywords.contains t && t.all isModuleNameChar then
        let m := (t.replace "«" "").replace "»" ""
        if !m.isEmpty && !m.startsWith "." then
          go ts true (m :: acc)
        else
          (acc.reverse, t :: ts)
      else (acc.reverse, t :: ts)
  go toks false []

/-- Imported module names (see `splitHeader`). -/
def parseImports (clean : String) : List String := (splitHeader clean).1

/-- Attribute names applied by `@[…]` and `attribute […]` in comment- and string-stripped source
    (bracket-nesting aware; `local`/`scoped`/`-` prefixes removed). Lean 4.36 lexes `@[` as one
    token, so `@` matches only when the next character is `[` (an as-pattern `xs @ [a, b]` is not
    an attribute). `attribute` must start at an identifier boundary. Guillemets (`«` … `»`) hide
    `[`, `]`, `(`, `)` and `,`, so `@[simp «]», init evil]` still sees `init`. -/
def attributeNames (clean : String) : List String :=
  let cs := clean.toList
  let rec body : Nat → List Char → Nat → Bool → List Char → List Char
    | 0, _, _, _, acc => acc.reverse
    | _ + 1, [], _, _, acc => acc.reverse
    | fuel + 1, c :: rest, depth, inGuillemet, acc =>
      if c == '«' then body fuel rest depth true (c :: acc)
      else if c == '»' then body fuel rest depth false (c :: acc)
      else if inGuillemet then body fuel rest depth true (c :: acc)
      else if c == ']' then
        if depth == 0 then acc.reverse else body fuel rest (depth - 1) false (c :: acc)
      else if c == '[' then body fuel rest (depth + 1) false (c :: acc)
      else body fuel rest depth false (c :: acc)
  let rec scan : Nat → List Char → Bool → List (List Char) → List (List Char)
    | 0, _, _, acc => acc
    | _ + 1, [], _, acc => acc
    | fuel + 1, c :: rest, prevIdent, acc =>
      let prev' := isIdentChar c
      if c == '@' && rest.head? == some '[' then
        let r2 := rest.tail!
        scan fuel r2 false (body (r2.length + 1) r2 0 false [] :: acc)
      else if !prevIdent && c == 'a' && (String.ofList (c :: rest.take 8)) == "attribute" &&
          match rest.drop 8 with
          | [] => true
          | d :: _ => !isIdentChar d then
        let r := (rest.drop 8).dropWhile (·.isWhitespace)
        match r with
        | '[' :: r2 => scan fuel r2 false (body (r2.length + 1) r2 0 false [] :: acc)
        | _ => scan fuel rest prev' acc
      else scan fuel rest prev' acc
  let bodies := scan (cs.length + 1) cs false []
  bodies.flatMap fun b =>
    -- split on top-level commas, ignoring `,` `(` `)` `[` `]` inside `«»`
    let items := (b.foldl (fun (st : Nat × Bool × List (List Char)) ch =>
        let (d, inGuillemet, parts) := st
        match parts with
        | [] => (d, inGuillemet, [])
        | cur :: done =>
          if ch == '«' then (d, true, (ch :: cur) :: done)
          else if ch == '»' then (d, false, (ch :: cur) :: done)
          else if inGuillemet then (d, true, (ch :: cur) :: done)
          else if ch == ',' && d == 0 then (d, false, [] :: cur :: done)
          else if ch == '(' || ch == '[' then (d + 1, false, (ch :: cur) :: done)
          else if ch == ')' || ch == ']' then (d - 1, false, (ch :: cur) :: done)
          else (d, false, (ch :: cur) :: done)) (0, false, [[]])).2.2.map (fun p => String.ofList p.reverse)
    items.filterMap fun item =>
      let ws := (wsWords item).dropWhile (fun w => w == "local" || w == "scoped" || w == "-")
      match ws with
      | w :: _ => some (String.ofList (w.toList.dropWhile (· == '-')))
      | [] => none

/-- Attributes allowed anywhere: they only steer elaboration/simp/codegen of kernel-checked
    declarations and cannot run user code. Everything else (`init`, `builtin_init`, `export`,
    `csimp`, `command_elab`, `macro`, …) is rejected; `extern` only in `ffiBindingModule`. -/
def allowedAttributes : List String :=
  ["simp", "inline", "noinline", "reducible", "irreducible", "semireducible", "specialize",
   "ext", "match_pattern", "elab_as_elim", "induction_eliminator", "cases_eliminator", "grind",
   "instance", "default_instance", "refl", "symm", "trans", "congr", "always_inline",
   "simp_all", "norm_cast"]

/-- `#`-commands allowed outside the audit modules (pure kernel queries and the audit commands).
    `#eval`, `#reduce`, `#guard` and every other `#`-command are rejected. -/
def allowedHashTokens : List String :=
  ["#", "#check", "#print", "#verify_lean_infer_axioms", "#verify_lean_infer_axioms_all",
   "#verify_lean_infer_axioms_closure", "#verify_lean_infer_axioms_wave"]

/-- Modules whose transitive imports reach `Lean` (the elaborator API). The audit modules may
    import `Lean`; the audit roots may import them but contain nothing besides imports and one
    audit command, so no code in a `Lean`-importing context escapes the `TRUSTED.md` lock. -/
def auditRootFiles : List String :=
   ["LeanInferProofs.lean", "LeanInfer/Audit/Driver.lean", "LeanInfer/Audit/Cpu.lean",
    "LeanInfer/Audit/Hexagon.lean", "LeanInfer/Audit/Packer.lean", "LeanInfer/Audit/Host.lean",
    "LeanInfer/Audit/Serve.lean"]

/-- External (non-`LeanInfer`) module prefixes a repository Lean file may import. Their pinned
    package sources are followed transitively by `runLintGates`, which rejects any path to `Lean`
    or `Lake`. `Init` is the prelude. -/
def allowedExternalPrefixes : List String := ["Init", "LeanNative.", "LeanSys."]

/-- Package directory under `.lake/packages` holding an external module. -/
def externalPackageDir (m : String) : Option String :=
  if m.startsWith "LeanNative." then some "lean-native"
  else if m.startsWith "LeanSys." then some "lean-sys"
  else none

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
    ("dsimproc_decl", "forbidden user simproc (`dsimproc_decl`)"),
    ("builtin_init", "forbidden module initializer (`builtin_init`)")
  ]
  let isLakefile := relPath == "lakefile.lean"
  let trustedMeta := auditElabModules.contains relPath || isLakefile
  let imports := parseImports clean
  let badImports :=
    if trustedMeta then [] else
    imports.filterMap fun m =>
      if m.startsWith "LeanInfer" then
        if (m == "LeanInfer.Proofs.AuditCore" || m == "LeanInfer.Proofs.AxiomAudit" ||
            m.startsWith "LeanInfer.Audit." || m == "LeanInferProofs") &&
            !auditRootFiles.contains relPath then
          some s!"{relPath}: `import {m}` re-exports `Lean`; allowed only in the audit roots"
        else none
      else if allowedExternalPrefixes.any (fun p => m == p || m.startsWith p ||
          m.startsWith (p ++ ".")) then none
      else some s!"{relPath}: `import {m}` is outside the allowed import set (Init, LeanInfer*, LeanNative.*, LeanSys.*; `Lean` only in the locked audit modules)"
  let badAttrs :=
    if auditElabModules.contains relPath then [] else
    (attributeNames clean).filterMap fun a =>
      if allowedAttributes.contains a then none
      else if a == "default_target" && isLakefile then none
      else if a == "extern" && relPath == ffiBindingModule then none
      else some s!"{relPath}: forbidden attribute `@[{a}]` (not in the allowed attribute set)"
  let badHash :=
    if auditElabModules.contains relPath then [] else
    (toks.filter (fun t => t.startsWith "#" && !allowedHashTokens.contains t)).eraseDups.map
      fun t => s!"{relPath}: forbidden elaboration-time command `{t}`"
  let rootShape :=
    if auditRootFiles.contains relPath then
      match (splitHeader clean).2 with
      | [c] => if c.startsWith "#verify_lean_infer_axioms" then [] else
          [s!"{relPath}: audit root must contain only imports and one audit command"]
      | _ => [s!"{relPath}: audit root must contain only imports and one audit command"]
    else []
  badImports ++ badAttrs ++ badHash ++ rootShape ++ forbiddenTokens.filterMap fun (badTok, msg) =>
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

/-- Core `LeanInfer/` import layering check. Uses the token-level header (`parseImports`), so a
    second `import` on the same line and a module name broken onto the next line are both seen. -/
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
    (parseImports clean).filterMap fun modName =>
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

  -- 3c. External packages imported by the repository must not reach `Lean`/`Lake` transitively
  let mut extQueue : List String := []
  for rel in allFiles do
    if rel.endsWith ".lean" && rel != "lakefile.lean" && !auditElabModules.contains rel then
      let clean := stripLeanCommentsAndStrings (← IO.FS.readFile (repoRoot / rel))
      extQueue := extQueue ++ (parseImports clean).filter (externalPackageDir · |>.isSome)
  let mut extSeen : List String := []
  let mut fuel := 10000
  while fuel > 0 do
    fuel := fuel - 1
    match extQueue with
    | [] => break
    | m :: rest =>
      extQueue := rest
      if extSeen.contains m then continue
      extSeen := m :: extSeen
      match externalPackageDir m with
      | none =>
        if !(m == "Init" || m.startsWith "Init.") then
          errors := errors ++ [s!"external import closure reaches `{m}` (only Init, LeanNative.*, LeanSys.* allowed)"]
      | some pkg =>
        let path := repoRoot / ".lake" / "packages" / pkg / ((m.replace "." "/") ++ ".lean")
        if !(← path.pathExists) then
          errors := errors ++ [s!"external module `{m}` not found at {path}"]
        else
          let clean := stripLeanCommentsAndStrings (← IO.FS.readFile path)
          extQueue := extQueue ++ parseImports clean
  if fuel == 0 then
    errors := errors ++ ["external import closure exceeded fuel"]

  -- 4. Every proof module must be imported by `LeanInferProofs.lean`, which runs the enumerated audit
  let rootPath := repoRoot / "LeanInferProofs.lean"
  if !(← rootPath.pathExists) then
    errors := errors ++ ["Missing LeanInferProofs.lean (axiom-audit root)"]
  else
    let rootTxt := stripLeanCommentsAndStrings (← IO.FS.readFile rootPath)
    let rootLines := rootTxt.splitOn "\n" |>.map wsWords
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
    "LeanInfer.Audit.Hexagon", "LeanInfer.Audit.Packer", "LeanInfer.Audit.Host",
    "LeanInfer.Audit.Serve"]
  for r in auditRoots do
    match importsOf.lookup r with
    | none => errors := errors ++ [s!"missing axiom-audit root {r}"]
    | some _ =>
      if r != "LeanInferProofs" then
        let rel := (r.replace "." "/") ++ ".lean"
        let txt := stripLeanCommentsAndStrings (← IO.FS.readFile (repoRoot / rel))
        let ls := txt.splitOn "\n" |>.map wsWords
        if !(ls.any (fun ws => ws == ["#verify_lean_infer_axioms_closure"])) then
          errors := errors ++ [s!"{rel} does not run #verify_lean_infer_axioms_closure"]
  let audited := importClosure importsOf auditRoots
  for (m, _) in importsOf do
    if m.startsWith "LeanInfer." && !m.startsWith "LeanInfer.Audit." &&
        !audited.contains m then
      errors := errors ++ [s!"{m}: module outside every axiom-audit root (LeanInferProofs, LeanInfer.Audit.*)"]

  return errors

end LeanInfer.Lint
