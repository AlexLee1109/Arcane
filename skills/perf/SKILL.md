---
name: perf
description: Measure bottlenecks, compare controlled workloads and preserve correctness while optimizing.
---

# Perf

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Define user-visible metric, workload, representative input, environment and acceptable regression budget. Establish baseline at the relevant artifact; use profiling or trace evidence to locate the limiting mechanism. Compare equivalent builds, data, cache/warmup conditions and concurrency. Repeat enough to expose noise; report distribution/range and sample size where meaningful. Never infer speedup from a changed workload or synthetic proxy alone.

Choose the smallest optimization tied to measured cost. Use isolated experiments when competing approaches exist. Verify functional equivalence, memory/resource effects and tail behavior as relevant. Keep a change only when evidence meets the agreed threshold or a documented tradeoff is approved. If measurement unavailable, state that performance is unverified. Return raw result pointers, conditions, before/after and caveats.
