---
name: perf
description: "Measure representative performance, identify the actual limiting mechanism and verify improvements."
---

# Performance
Define target metric, workload, success threshold (or report measured tradeoff if unspecified) and correctness constraints. Establish repeatable baseline on exact SHA: environment, versions, data size, warmup, sample count, load, measurement method and variability. Profile before optimizing; distinguish CPU, I/O, DB, locks, network and allocation; find evidence for the limiter rather than guessing. Test hypotheses in isolation. Change code only as designated write owner under build/pr rules; otherwise propose the smallest improvement. Compare before/after under equivalent conditions; record raw measurements, median/tail where relevant, variance, errors, throughput/latency tradeoffs and correctness. Rule out skipped work, cache artifacts and altered workloads. Keep only improvements that earn their complexity; report inconclusive results. No production load tests or unauthorized data, no merges in read-only role.

## Operating contract
In a Managed Devin child, apply the complete `akane-worker` skill supplied or verifiably loaded by Akane before taking action. If it is missing, report BLOCKED for delegated writes and merges; never infer authority from role name alone.
Follow authorized repository instructions, Citi security/data-handling policy, and the parent brief. No production access, deployments, restricted-data transfers, approval bypass, or writes outside authorized scope. Do not invent evidence. A specialist never creates child sessions. In a Managed Devin child, confirm the goal, role, repository, assigned ref and actual SHA before acting. Report PASS (assigned outcome proven), ISSUES (confirmed defect or incomplete requirement), or BLOCKED (missing capability or prerequisite). Report unrun checks and uncertainty explicitly. For a standalone invocation, use the user-approved scope; ask only if a material permission or irreversible decision is missing.
