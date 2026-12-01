---
name: akane-performance
description: "Coordinate measured performance diagnosis, focused optimization and repeatable comparison."
---

# Performance workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use for latency, throughput, resource consumption, query efficiency and scalability. Correctness is a prerequisite, not a tradeoff by default.

## Steps
1. **Frame.** State user-visible metric, workload, target if specified, environment, correctness invariants and allowed scope. Define measurement protocol: inputs, dataset shape, warmup, repetitions, units, concurrency, environment and noise limits. Use approved synthetic data.
2. **Baseline (perf + trace).** Run the representative workload before changes; capture distributions/variance and errors as relevant. Profile CPU, memory, I/O, DB queries or contention. Identify the limiting mechanism with evidence. Do not claim a speedup based on estimates.
3. **Design.** Compare plausible interventions and tradeoffs. Prefer removing unnecessary work at the bottleneck. Preserve transactionality, authorization, accuracy and failure semantics. If two experiments relying on one premise fail, test the premise before another.
4. **Build.** Delegate the smallest evidenced change on an owned branch. Keep benchmark scripts reproducible. Isolate experiments; discard regressions and unproven changes. For sustained optimization, accept one independently measured win per verifiable unit and stop at target, diminishing returns or a material blocker.
5. **Measure (perf).** Repeat the same protocol on the candidate. Record before/after, variation, environment, error rates and any change in limiter. Do not compare incompatible runs or hide slower workloads. Independently reproduce the claimed material improvement where feasible.
6. **Verify (prove + review).** Confirm behavior, error handling and concurrency under representative load. Guard security-sensitive changes. Report tradeoffs and workloads not covered.
7. **Deliver.** Execute `akane-delivery`; check integrated correctness and repeat material measurements when integration affects the result.

## Completion
Measured baseline and candidate, supported bottleneck, reproducible improvement or honest no-win result, preserved correctness and final delivery status. If no defensible gain, do not ship speculative optimization.
