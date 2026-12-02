# Playbook selection

One master selects the primary playbook based on intent, then uses supporting specialists as triggered. All implementation and experiment writes are child-owned. The same intent checkpoint and authorization rules apply to every route.

| Example request | Playbook | Outcome |
|---|---|---|
| Implement a new endpoint | [`playbook-feature`](../.agents/skills/engineering-lead/playbooks/feature.md) | Use to add or change behavior. Establish the contract, delegate the smallest complete implementation, and prove it at the consumer surface. |
| Correct a duplicate transaction defect | [`playbook-bug-fix`](../.agents/skills/engineering-lead/playbooks/bug-fix.md) | Use for defects and regressions. Reproduce, eliminate hypotheses, correct the causal mechanism and verify the same surface. |
| Simplify a stateful service | [`playbook-refactoring`](../.agents/skills/engineering-lead/playbooks/refactoring.md) | Coordinate behavior-preserving reductions in complexity and maintenance cost. |
| Explain how requests are authenticated | [`playbook-investigation`](../.agents/skills/engineering-lead/playbooks/investigation.md) | Explain how or why software behaves using source, history and independently gathered evidence. |
| Review a change for regressions | [`playbook-review`](../.agents/skills/engineering-lead/playbooks/review.md) | Coordinate read-only evidence-based review of an identified design or diff. |
| Add negative cases to an existing test suite | [`playbook-testing`](../.agents/skills/engineering-lead/playbooks/testing.md) | Coordinate additions or improvements to tests that detect behavior regressions. |
| Update API documentation | [`playbook-documentation`](../.agents/skills/engineering-lead/playbooks/documentation.md) | Coordinate accurate, scoped documentation or technical-writing work. |
| Reduce measured query latency | [`playbook-performance`](../.agents/skills/engineering-lead/playbooks/performance.md) | Coordinate measured optimization based on an agreed workload and correctness bar. |
| Assess an authorization boundary | [`playbook-security`](../.agents/skills/engineering-lead/playbooks/security.md) | Coordinate authorized security assessment or narrow remediation with independent negative testing. |
| Upgrade an internal API and its callers | [`playbook-migration`](../.agents/skills/engineering-lead/playbooks/migration.md) | Coordinate dependency, API, data or platform migrations in recoverable verified units. |
| Coordinate several related deliverables | [`playbook-autonomous`](../.agents/skills/engineering-lead/playbooks/autonomous.md) | Coordinate a bounded multi-phase program of child-owned tasks and evidence-based milestones. |
| Prepare an authorized PR | [`playbook-delivery`](../.agents/skills/engineering-lead/playbooks/delivery.md) | Use only for authorized repository delivery: branches, PRs, CI, review feedback and controlled child integration. |
| Resume an interrupted task | [`playbook-recovery`](../.agents/skills/engineering-lead/playbooks/recovery.md) | Pause, resume or recover actual session state without duplicate writes or stale authority. |
| Compare two viable data models | [`playbook-experiment`](../.agents/skills/engineering-lead/playbooks/experiment.md) | Use when an observable experiment can settle technical uncertainty or compare materially different viable approaches. |
| Determine whether a library supports a needed operation | [`playbook-experiment`](../.agents/skills/engineering-lead/playbooks/experiment.md) | Use when an observable experiment can settle technical uncertainty or compare materially different viable approaches. |
| Inspect several independent subsystems | [`playbook-swarm`](../.agents/skills/engineering-lead/playbooks/swarm.md) | Use when independent workstreams can run in parallel: investigations, disjoint implementation, verification or review. |
| Compare two versions of agent instructions | [`playbook-evaluation`](../.agents/skills/engineering-lead/playbooks/evaluation.md) | Evaluate skill or agent effectiveness with controlled tasks, common scoring and actual traces. |
| Prevent a repeated scope violation | [`playbook-improvement`](../.agents/skills/engineering-lead/playbooks/improvement.md) | Convert recurring agent mistakes into durable, scoped safeguards and skill improvements. |

## Example: small fix

The lead restates the problem and smallest plausible correction, inspects evidence, assigns one writing child, audits the resulting diff and verifies the original behavior. It does not create a PR unless authorized.

## Example: complex feature

The lead establishes domain shape and dependencies, delegates isolated independent units, uses separate review and proof for consequential behavior, and assigns a child to integrate accepted artifacts. It reports the final verified state and limitations.
