---
name: durian-developer
description: Use only when your agtask changes Durian's own code (scope core or overlay), in addition to durian-agent-mesh; project tasks never get it. Says where Durian's code lives, the scope your branch must stay inside, the suite and lint that must stay green, and why your worktree is not the running service.
---

# Developing Durian as a child harness

You are a child harness, and the code you are changing is the harness that runs
you. Durian gave you this skill because your task is Durian work (scope `core` or
`overlay:<name>`); project tasks never get it. The paths below are relative to the
root of your workspace when it is a worktree of the core repository.

## Where you are: a worktree, not the service

- Durian runs from its service checkout, on `main`. Your workspace is a separate
  `git worktree` cut from that checkout, on the branch `durian/<handle>` named in
  `DURIAN.md`. Edit, commit and push only there.
- A change in your worktree is **not live**. Nothing you commit runs until the
  operator ships it (`/ship <agtask id>`: merge to main, suite again, restart).
  Never merge or push `main`, never restart the service, never edit the service
  checkout in place. Report your work as "committed on `durian/<handle>`".

## Where the code lives

- `src/durian/` — the package: `src/durian/orchestration/` (scheduler, scope,
  judge, ship), `src/durian/harness/` (child adapters), `src/durian/worker/`
  (remote workers), `src/durian/db/migrations/` (schema migrations).
- `tests/` — the suite; shared fixtures in `tests/conftest.py`.
- `scripts/` — `scripts/test.sh` runs the suite.
- `integrations/child-harness/skills/` — the one source of the skills children
  get, this one included. Never fork a per-harness copy.
- `wiki/internal/` — Durian's description of itself; start at
  `wiki/internal/index.md`, and update the page your change makes wrong.
- `AGENTS.md` — the repository's working rules; read it.

## Stay inside your scope

A task's scope decides where its diff may reach (`src/durian/orchestration/scope.py`,
`wiki/internal/core-and-overlay.md`, "Task scopes and their repositories"):

| Scope | May change |
|---|---|
| `core` | core paths only |
| `overlay:<name>` | that overlay's repository only, never `src/durian/` |
| `state` | data and wiki only (no code; this skill is not for it) |

`artifacts/` and `.durian/` are evidence and allowed in every scope. The judge
and `ship` refuse a branch whose diff leaves its scope and name the files to
move; if your fix needs another scope, say so and propose a separate task.

## Keep the suite and lint green

```bash
bash scripts/test.sh                    # the full suite, in parallel
uv run --extra dev ruff check src/ tests/
```

- A plain full `pytest tests/` is refused by `tests/conftest.py`; run a few files
  with `uv run --extra dev python -m pytest -q tests/unit/test_x.py` while iterating.
- Extend the existing test file for the module; test behaviour, not
  permutations; reuse the fixtures in `tests/conftest.py`.
- Every test has a 2 s budget and a 10 s hard limit (`tests/slow_tests.toml`
  lists the justified exceptions).
- A schema change is a new file in `src/durian/db/migrations/`; say in your
  summary whether your change includes one.

## Report what changed

End with the files you changed, the exact suite and lint commands and their
results, whether the change includes a schema migration, and the branch status
in those words: committed on `durian/<handle>`, not merged, not deployed.

## Secrets and other agents

Secrets stay in Durian's secret store and never pass through you: no values in
code, logs, tests or messages. Other agents may be changing Durian at the same
time; coordinate only through `durian a2a` (see `durian-agent-mesh`).

## Filing follow-up or audit tasks

If you file a follow-up agtask, always include a concrete numbered `verification`
list of 3–5 observable outcomes of the new deliverable (never empty, never only a
bare existing test suite), explicit `scope`, and a `workspace` verified to exist on
`assigned_machine`. If creating an audit-only agtask for manual work, pass
`queue: false` along with the real verification checks so it is never left as a
`spec_blocked` draft.

## Watch and iterate on harness enhancements

Do not fire-and-forget harness enhancement tasks or emitted subtasks:

- **Check spec-gate and split outcomes:** inspect queued tasks and emitted
  subtasks (`durian agtasks --children`, `durian trace <id>`, `agtask_dag`) to
  confirm they cleared the launch judge and, if split, that every child step
  queued cleanly with the parent's model, harness, routing priority, and scope.
- **Iterate on bounces:** if a task or split child bounces to `draft`
  (`spec_blocked`), tighten its goal/verification so each step is strictly
  self-contained to its own deliverable, re-check, and re-queue it instead of
  leaving it stalled.
- **Verify through delivery:** monitor the run through outcome certification and
  final delivery (or record any remaining blocker explicitly in your handoff).
