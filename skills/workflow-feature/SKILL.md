---
name: workflow-feature
description: Coordinate delivery of requested behavior through minimal design, child implementation and observable acceptance.
---

# Workflow feature

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

1. Confirm the intent checkpoint. Read relevant callers and constraints; establish the smallest complete feature, not a broad platform redesign. Identify acceptance cases and unchanged contracts.
2. Use `design` if interfaces, state or ownership cross boundaries. Identify prerequisite gates, independent work, shared resources and the minimum safe number of owners. Prototype a consequential unknown rather than guess. No master code.
3. Assign one or more real builders with `worker-contract` and `build`; include chosen shape, owned paths, base, tests and non-goals. Each child delivers a verifiable unit; parallelize only isolated, disjoint writers. Dependencies consume accepted artifacts, not promises.
4. Audit candidate diff, `prove` actual behavior and relevant negative paths. For material boundary/risk changes use separate `review` and verifier children. Assign fixes back to the owner; recheck changed criteria.
5. In local mode use authorized child handoff. In authorized PR mode route `workflow-delivery`. Report achieved behavior, evidence, unchanged scope and gaps.
