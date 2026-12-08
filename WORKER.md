# `lean-infer` Worker Contract (`WORKER.md`)

Read this contract before editing any file in a delegated wave worktree:

1. **Frozen Specifications**: Never weaken or edit `LeanInfer/Spec.lean` or `TRUSTED.md` without an explicit spec-owner task.
2. **Strict Hygiene (`linfer lint`)**:
   - `0 sorry`, `0 admit`, `0 sorryAx`, `0 native_decide` (`0 ofReduceBool`), `0 trustCompiler`.
   - Default `LeanInfer` core modules must keep `0 import Lean` and never import `LeanInfer.Proofs` or opt-in hardware targets.
   - Every file under `c/` must appear in `TRUSTED.md` with its exact line count.
3. **Single-File Disjoint Ownership**: Edit **only** the exact file(s) assigned in your mission prompt. Do not run `maxwell record` in your shell and never disable CI/lint checks.
4. **Memory-Bounded Lean Builds (`lean-builds`)**:
   - Preserve inherited `ELAN_HOME` and `TURBO_LEAN_HOME`; never copy `.lake` or `~/.elan`.
   - Use `/var/lib/sandboxed-node/work/caches/bin/turbo-lean check <file.lean> --max-memory-mb 6144 --no-auto-worktree-link` (or `LEAN_NUM_THREADS=1 lake build <Target>`) with `--jobs 1`.
5. **Delivery**: Commit only your owned file(s) on your assigned branch with provisioned git signing and push immediately (`git push -u origin <branch>`). Report commit SHA, verified theorems/tests, evidence tier, and `DONE` / `BLOCKED`.
