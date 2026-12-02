# Playbook autonomous

Follow `engineering-lead` and `worker-contract` role and authority boundaries. The lead delegates all writes.

- Restate program outcome, non-goals, allowed effects, target, cost/time/concurrency limits and stop conditions. Split into milestones each with artifact, prerequisites, ownership and acceptance.
- Use `session-control` and `decision-log`; record actual native receipts. Launch ready independent work without waiting on unrelated tasks, but serialize overlaps.
- Assign one accountable owner per deliverable from implementation through correction; separate verifiers validate consequential work. Keep main context to decisions and evidence pointers, not full child transcripts.
- At each milestone audit artifacts and gates, update dependencies, and dispatch only authorized next tasks. Never invent unattended capability or continue outside the budget.
- Handle interruptions through `playbook-recovery`. If PR delivery authorized, route `playbook-delivery` with exact grants; final PR never automatically merges.
- Report completed, pending, blocked and cancelled work separately.
