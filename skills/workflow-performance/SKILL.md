---
name: workflow-performance
description: Coordinate measured optimization based on an agreed workload and correctness bar.
---

# Workflow performance

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Restate metric, user impact and preservation requirements; establish baseline with `perf`. Delegate profiling to a scoped investigator and confirm bottleneck from evidence rather than intuition. If several approaches remain viable, assign isolated experimental children; compare equivalent workloads and limits. Choose the smallest justified optimization, define target and correctness tests, then assign a builder. A separate verifier measures the final snapshot under comparable conditions and exercises functional behavior. Check regressions in resource use and relevant tails; retain only justified tradeoffs. Report measured values, conditions, variance, limitations and proof. Do not turn a performance question into code changes without permission.
