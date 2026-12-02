---
name: workflow-refactoring
description: Coordinate behavior-preserving reductions in complexity and maintenance cost.
---

# Workflow refactoring

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Identify the concrete maintenance problem and unchanged public behavior. Establish baseline behavioral checks and relevant compatibility boundaries. Use `simplify` and `design` to identify redundant representations, needless wrappers or confusing ownership; prefer fewer moving parts over new abstraction. Limit cleanup to granted scope. For uncertain equivalence, use a child prototype.
Assign an authorized builder to make small, individually checked transformations; separate mechanically reversible edits from behavior changes. Do not sneak in feature or dependency upgrades. Child removes only newly orphaned code unless existing dead paths are explicitly in scope. Use independent review for broad or cross-boundary changes and compare public behavior before/after. Report what became simpler and what evidence supports equivalence; no automatic PR if local-only.
