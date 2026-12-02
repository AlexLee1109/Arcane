---
name: workflow-autonomous
description: Coordinate a bounded multi-phase program of child-owned tasks and evidence-based milestones.
---

# Workflow autonomous

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Restate program outcome, non-goals, allowed effects, target, cost/time/concurrency limits and stop conditions. Split into milestones each with artifact, prerequisites, ownership and acceptance. Use `session-control` and `decision-log`; record actual native receipts. Launch ready independent work without waiting on unrelated tasks, but serialize overlaps. Assign one accountable owner per deliverable from implementation through correction; separate verifiers validate consequential work. Keep main context to decisions and evidence pointers, not full child transcripts.
At each milestone audit artifacts and gates, update dependencies, and dispatch only authorized next tasks. Never invent unattended capability or continue outside the budget. Handle interruptions through `workflow-recovery`. If PR delivery authorized, route `workflow-delivery` with exact grants; final PR never automatically merges. Report completed, pending, blocked and cancelled work separately.
