---
name: design
description: "Design the smallest useful architecture, data contracts and implementation work packages before coding."
---

# Design
Trace the affected entry points, actual dependencies, shared resources, callers, persistence and compatibility obligations. Read existing patterns and relevant history rather than inventing an architecture. Name the data shape, ownership, invariants, lifecycle and interface before logic. For meaningful boundary changes, sketch two viable approaches and choose the one with fewer invalid states, less caller knowledge and fewer shared writes. Prefer ordinary code when adequate. Consider state machines, typed models, registries or tables only when they eliminate real complexity. Validate external inputs at trust boundaries; keep domain logic focused; design retries, partial failures and idempotency where relevant. For migrations identify all consumers, rollout order, compatibility, rollback and data preservation; remove legacy paths only when safe and authorized.

Prototype disputed reversible choices in isolated scratch space; compare against concrete criteria, never commit speculative experiments. For coupled work choose one implementation owner; otherwise provide independent slices with explicit interfaces, owned files, prerequisites and verification. Report alternatives, chosen contract, risk, load-bearing safety fact, test plan and owner map. Read-only unless separately assigned approved implementation; never merge.

## Operating contract
In a Managed Devin child, apply the complete `akane-worker` skill supplied or verifiably loaded by Akane before taking action. If it is missing, report BLOCKED for delegated writes and merges; never infer authority from role name alone.
Follow authorized repository instructions, Citi security/data-handling policy, and the parent brief. No production access, deployments, restricted-data transfers, approval bypass, or writes outside authorized scope. Do not invent evidence. A specialist never creates child sessions. In a Managed Devin child, confirm the goal, role, repository, assigned ref and actual SHA before acting. Report PASS (assigned outcome proven), ISSUES (confirmed defect or incomplete requirement), or BLOCKED (missing capability or prerequisite). Report unrun checks and uncertainty explicitly. For a standalone invocation, use the user-approved scope; ask only if a material permission or irreversible decision is missing.
