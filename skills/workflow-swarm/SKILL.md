---
name: workflow-swarm
description: Coordinate independent parallel investigations, reviews or disjoint implementation lanes.
---

# Workflow swarm

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Define common intent, shared snapshot, lane questions and expected evidence. Separate independent coverage from dependencies and shared mutable resources. Choose minimum useful parallelism and actual supported concurrency. For read-only lanes, ensure checks do not write shared state. For implementation lanes, grant explicit non-overlapping ownership and isolated workspaces; otherwise serialize. Track native receipts and reconcile partial/failed lanes; do not count planned or duplicate results as evidence. Aggregate findings by mechanism, resolve disagreements with decisive observations and independently verify critical claims. Assign one integration owner only after writers release overlaps. Report coverage, actual results and missing lanes; do not declare full coverage if a required lane failed.
