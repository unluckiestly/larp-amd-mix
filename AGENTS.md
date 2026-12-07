# AGENTS.md — Contributor & AI Agent Rules for `larpcity/larp`

Keep work focused, verified, and lightweight. All AI agents (Claude Code, Codex, Cursor, Copilot, custom harnesses) and contributors must follow these rules before creating issues, opening PRs, or posting reviews.

## 1. Hard Invariants (Never Violate)
- **PR #376 PSO blob scoping (`crates/larp-gpu/src/pipeline/blobs.rs`):** Never weaken native Windows per-adapter / per-driver / per-PIX scoping. `legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory` must pass.
- **Platform gating (`CONTRIBUTING.md` Rule 2):** AMD-only and Linux/Wine-only workarounds must be gated behind `is_amd()` / `on_wine()` or target `amd-test` / `linux-test` — never break Windows NVIDIA `main`.
- **No binaries or copyrighted assets:** Never commit `.exe`, `.dll`, `.pdb`, `.zip`, game dumps, proprietary SDKs, or trademarked game titles.
- **Pure LF on `linux/*`:** Every `linux/*.sh` and `linux/*.env` file must be pure LF (`0` CR bytes) and pass `bash -n`.
- **Valid `locales/*.json`:** Every locale file must parse as valid UTF-8 JSON (checked in Hygiene CI).
- **Shader cache & milestones:**
  - `Cache: NONE` (does not touch `crates/larp-shader/`, `shaders/`, `crates/larp-gpu/src/shader_cache.rs`, or blob keys) -> target the active `Cache: NONE` milestone.
  - `Cache: PARTIAL` / `Cache: FULL` (touches `crates/larp-shader/`, `shaders/`, or `crates/larp-gpu/src/shader_cache.rs`) -> batch into the active `Cache: FULL` milestone. Any new `crates/larp-shader/src/` module outside `emit/by_hash/*.rs` and `emit/sites/table.rs` must be registered in `larp_shader::sources()` (`crates/larp-shader/src/lib.rs`) so stale translations are never silently reused.

## 2. Issues & Bug Reports (NEVER Create Duplicates)
- **Mandatory search before filing:** Before running `gh issue create` (or opening a new issue), **always search** open and recently closed issues (`gh issue list -R larpcity/larp --state all --search "<keywords>"`).
- **Append to existing issues instead of opening a new one:** If a matching open issue already exists (same crash code, same GPU/driver symptom, or same feature), **post your hardware, build commit, and logs as a comment (`gh issue comment`) on that existing issue** — do NOT open a duplicate.
- **Required fields for bug reports:** Exact LARP version/commit, GPU + driver, OS/Proton, profile (`series-s` / `series-x`), env vars/mods, and `bin\larp.exe zip-logs` (plus `LARP_D3D12_DRED=1` for `0x887A0005` / `0x887A0006` GPU hangs).
- **Stay strictly on-topic:** No speculative threads, off-topic chat, or logless one-liners.

## 3. Opening Pull Requests
- **Check existing PRs first:** Search open PRs (`gh pr list -R larpcity/larp --search "<keywords>"`) before opening a competing PR; contribute to or reference existing work where possible.
- **One focused change per PR:** No unrelated refactors, formatting sweeps, or mega-PR bundles.
- **Before / After evidence required for `perf`, `shader`, and `gpu` PRs:** Include measured numbers (`larp translate --jobs 8 <path>` wall time — note `translate` requires an explicit `<path>`, with no `LARP_GAME_DIR` fallback — DXIL byte delta, FPS / frame-time p99, or VRAM/RAM delta). For `larp-shader/`, confirm both **wave32 (NVIDIA)** and **wave64 (AMD)** impact. For `larp-gpu/` / RT, check D3D12/Vulkan spec validity (Debug Layer / validation / DRED).
- **Regression test required (code/bugfix PRs):** Add a unit test covering the fixed edge case or invariant (not required for pure `docs/`, `locales/*.json`, or `linux/*.sh` PRs).
- **Honest verification:** Only check build/test/hardware boxes you actually ran.

## 4. Reviewing Pull Requests (Humans & Review Agents)
- **Always read all existing reviews and comments first** so you never repeat already-raised points or miss fixes pushed in later commits.
- **Verify against the exact PR head SHA** and real source lines — never guess line numbers or spec rules.
- **Be concrete and concise:** Cite `file:line`, explain the exact bug/spec rule, and use `COMMENT` (not `APPROVE`) if runtime/hardware checks are still needed.
- **Fork CI safety:** Never click "Approve and run" on a first-time fork PR modifying `.github/workflows/`, `**/build.rs`, or `**/Cargo.toml` without inspecting those changes first.
