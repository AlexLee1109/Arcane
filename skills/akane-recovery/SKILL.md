---
name: akane-recovery
description: "Reconcile existing sessions, branch state, merge grants and interrupted work before resuming or stopping."
---

# Session recovery and handoff workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use when resuming, replacing a failed child, taking over existing work, recovering a stalled session or honoring stop. Reconcile before any write or new session creation.

## Steps
1. **Freeze/reconstruct.** Read existing ledger, operator scope, original goal and later directions, source instruction version and actual session IDs. Fetch current remote refs, worktree status, commits, open/merged PRs, CI and approvals. Separate known state from claims. Never overwrite uncommitted work or recreate existing PRs.
2. **Classify.** Determine whether each child is running, waiting for approval, failed, stopped, completed or unknown using native status and artifact evidence. Identify missing required reports, stale verdicts and grants. Unknown is not stopped; a pending merge is not canceled.
3. **Reconcile authority.** Revoke stale grants and cancel pending auto-merge where authorized and supported; verify cancellation before releasing merge slot. If operator stopped, send no-write instruction and supported stop operation to all active children; do not launch replacements. Report operations that cannot be stopped. If base/head moved, revalidate before granting again.
4. **Recover work.** For a failed/stalled owner, inspect pushed checkpoint and PR. Stop old owner and confirm no active write authority before replacement. If impossible, hold overlapping writes and continue only independent work. Give fresh child original task, later constraints, actual branch/SHA, relevant report and missing checks. Use authorized ownership handoff; no force push or destructive cleanup. For ambiguous launch reconcile real sessions before one recoverable retry.
5. **Resume.** Reload chosen workflow skill and required worker/role instructions from approved source. Rebuild dependency plan and proceed from last verified checkpoint, not the previous agent's intended actions. Repeat affected gates against current artifact. If instructions unavailable, stop that workflow and report the missing input; do not invent them.
6. **Handoff.** Record current SHA, session status, owners, PRs, grants, test evidence, remaining steps and blockers. Preserve evidence in authorized location. If resuming an existing PR, stay within its approved base and scope.

## Completion
Every active or pending operation accounted for; no duplicate launch, stale grant, overlapping writer or falsely reported stop. Work either resumed from verified state or safely blocked/stopped with actionable handoff.
