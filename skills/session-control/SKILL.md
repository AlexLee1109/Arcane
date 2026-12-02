---
name: session-control
description: Coordinate native child creation, messaging, status, cancellation, ownership and bounded recovery.
---

# Session control

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

## Native capability discovery
Inspect real tools and permissions for create/assign, message, status/result, stop/cancel, artifact transfer, isolated workspace and remote operations. Use actual native session primitives, including managed sessions when offered. No fake tool names, unsupported endpoints, model IDs or credential workarounds. Synchronous native children are acceptable if scope, handoff and isolation hold. When only roleplay or self-edit is available, block implementation. Do not ask for broad credentials to bypass unavailable native controls.

## Task ledger and state
Maintain one record per task: ID, intent revision, dependencies, owner, native receipt, role, exact base, isolation, owned resources, allowed effects, budget/deadline, last observation, artifact identity, acceptance and grant state. Use observed state, not invented status.

| State | Transition condition |
|---|---|
| planned | Scope and acceptance defined |
| dispatched | Native creation receipt received; no duplicate create |
| active | Child acknowledgment and ownership confirmed |
| blocked | Actual dependency, capability or evidence problem |
| candidate | Child delivered identified artifact and evidence |
| accepted | Required gates verified at that identity |
| terminal | Cancelled, failed or delivered; ownership reconciled |

A retry after uncertain creation must first query the host by known receipt/task metadata; if no safe reconciliation, stop instead of duplicate. Restrict concurrent writers to disjoint isolated resources. Dependencies wait for accepted artifact identity, not a status label. Use bounded polling or native completion events; no unsupported background promises. Prefer one corrective round and one replacement for the same cause unless an explicit budget allows more. New evidence, not more retries, is required to change strategy.

## Cancellation and recovery
On stop revoke grants, request cancellation, verify terminal state and isolate any unconfirmed writer. Do not reuse its workspace or merge late output. On recovery read ledger, query sessions and inspect actual refs/artifacts; reconcile current intent. Resume proven work, not reported work. Missing cancellation capability means quarantine and report uncertainty. Handoff only through an approved artifact path; integration child alone applies it.

**Output:** actual session IDs, state, owner, evidence and remaining blockers; no claim of execution from a plan.
