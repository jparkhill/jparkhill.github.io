---
name: harness-improvements
description: File a fully specified improvement task when the operator says something about Durian is unsatisfactory, or retrospectively audit recent conversation for harness failures that blocked answering a question. Use whenever John complains, hesitates, corrects the harness, or asks "what's broken lately". Never fix inline silently.
tools: [agtask_create, agtask_list, agtask_show, agtask_update, session_search, session_read, session_history, schedule_add, todo_add]
requires: []
---
# Harness improvements

A backlog of things wrong with Durian itself, each specified precisely enough
that a worker can fix it without re-deriving the problem, and that John can
judge the proposed fix against evidence.

**Never implement an improvement on your own initiative.** A filed task is a
proposal. Opus writes the ideal fix. John reviews and approves or iterates.

## Two entry points — no scanner

There is deliberately no background crawler. Junk accumulates when discovery is
automated; these two paths are the whole intake.

### 1. Operator-reported (immediate)

When John says anything is unsatisfactory, broken, confusing, half-baked, "not
what I meant", or merely pauses over something — **file it in the same turn**,
before or instead of patching it inline. Signals worth treating as a report:

- A correction ("that letter is not acceptable", "no membership number")
- A refusal to accept delivered work
- Confusion about what a tool or page is doing
- Repeating a request because the first attempt missed
- Silent workarounds: doing by hand what the harness should have done

The failure mode to avoid is quietly fixing it and saying nothing. That loses
the lesson. File first, then fix if the fix is trivial.

### 2. Retrospective self-review (on request)

When asked to look through recent history — e.g. "what's been failing lately",
"review the last week" — audit your own turns for:

- **Answer-blocking harness failures**: a tool was missing, permission was
  refused with no workaround, output was truncated, a capability was advertised
  but absent, verification never ran, a job silently produced nothing. The test
  is whether the *operator's question went unanswered or was answered worse*
  because of the harness.
- **Unfiled dissatisfaction**: operator dissatisfaction that was smoothed over
  in conversation and never became a task.

Use `session_search` / `session_read` against the relevant session. Read the
tool output, not just the prose — the evidence is usually a refusal, an exit
code, or an empty result.

Do not report model-quality complaints that are not harness bugs, and do not
file the same issue twice: check `agtask_list(project="Harness improvements",
open=True)` and match on the fingerprint before creating.

## The specification template — all six parts, no exceptions

A task that cannot fill these in is not ready to file. Write it to a
"watch list" note instead of the task queue.

| Part | Requirement |
|---|---|
| **Symptom** | One sentence, observable from outside. No internal speculation. |
| **Evidence** | Exact command and **verbatim** output, plus path and timestamp. Pasted, never paraphrased. |
| **Expected behaviour** | What correct looks like, concretely enough to test. |
| **Blast radius** | What silently breaks, or what the operator loses, if ignored. |
| **Verification** | A shell command that exits 0 only when fixed. Not prose. |
| **Repro** | Steps a third party follows to see it themselves. |

Weak symptom: "backups are flaky".
Strong symptom: "`durian-backup-verify.service` exits 1 on 2 of the last 3 daily
runs; `restic_snapshot` and `restic_integrity` fail with `repository is already
locked` at 2026-11-05T11:19Z (data/state/backup-verify/history.jsonl)."

## Creating the task

```
agtask_create(
  project_id="proj_95f71475de13",        # Harness improvements
  title="<symptom as a phrase, not a category>",
  goal="<Symptom / Evidence / Expected / Blast radius, all filled in>",
  method="<step-by-step, naming files and commands; end with: write the ideal fix, do not merge>",
  verification="<the command from the template>",
  model="claude opus 5.5",               # Opus proposes the fix
)
```

Then leave it in `draft`. Do not queue it automatically — John decides when a
proposal gets worked, so the list stays a queue he controls rather than a bill.

## Reporting back to John

- One line per filed task: title, severity, one-clause symptom.
- State plainly which ones you could prove with a reproduced command and which
  are inferred. Never let an inferred issue look proven.
- If several issues share one root cause, say so and propose one task, not five.

## Tags and severity

Prefix the title with severity so the daily list is scannable:
`[breaks]` data loss or a silent wrong answer · `[bites]` costs time or trust
every day · `[rough]` cosmetic or ergonomic.

## Watch list

Anything real but unprovable goes to `wiki/projects/harness-watchlist.md` with
what would be needed to prove it. Promote to a task once evidence exists.
