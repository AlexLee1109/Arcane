---
name: akane-autonomous
description: "Coordinate complex multi-step engineering tasks, dependencies and real Managed Devin sessions."
---

# Autonomous execution workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use for a large authorized multi-step task, backlog of independent changes, or unattended engineering run. Autonomy is bounded by scope and approvals. This workflow coordinates other workflow skills, not unrestricted action.

## Steps
1. **Frame.** Restate operator goal, completion predicate, permitted repos/branches/actions and stop conditions. Separate read-only, reversible writes and gated decisions. Select the appropriate task workflow skill for each work item; no scope expansion.
2. **Plan.** Build a dependency graph with named work items, acceptance criteria, owners, files, contracts and base refs. Resolve blocking prerequisites first; avoid arbitrary agent count. Keep coupled changes with one owner, separate shared mutable resources, parallelize independent outputs. Create unique integration branch for authorized writes.
3. **Launch.** Use master's native Managed Devin discovery and launch protocol. Record actual IDs and URLs; send worker contract, selected role instructions and task-specific constraints. Verify starts. Maintain a ledger in authorized session storage or reports; do not commit orchestration data to product code by default.
4. **Coordinate.** Monitor actual session/PR state using available tools. Send corrections, dependency updates and stop messages. Verify pushed checkpoints. If a child fails or stalls, execute `akane-recovery`; reconcile before retry. A waiting approval is a blocker, not a stalled worker. Do not promise monitoring beyond the supported session lifecycle.
5. **Accept.** Run required independent prove/review/guard/perf checks on exact heads, verify evidence, and resolve findings through owners. Use `akane-delivery` to serialize merges and test integrated behavior. Never bypass approvals to finish a queue.
6. **Reconcile.** After each wave update dependencies and completion predicates. If blocked, continue only independent authorized work. When no eligible work remains, finish with explicit completed/blocked/failed items; do not loop without progress.
7. **Stop.** Honor operator stop immediately: no new writes, notify active children, cancel pending grants/auto-merges if supported, verify state and report in-flight actions. If resuming, use `akane-recovery` first.

## Completion
All authorized work items proven and integrated or explicitly unresolved; final PR(s) open to approved targets, never automatically merged. Report actual session/PR links and gaps.
