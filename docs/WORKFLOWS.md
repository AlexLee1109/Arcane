# Workflow selection

One master selects the primary workflow based on intent, then uses supporting specialists as triggered. All implementation and experiment writes are child-owned. The same intent checkpoint and authorization rules apply to every route.

| Example request | Workflow | Outcome |
|---|---|---|
| Implement a new endpoint | [`workflow-feature`](../.agents/skills/workflow-feature/SKILL.md) | Coordinate delivery of requested behavior through minimal design, child implementation and observable acceptance. |
| Correct a duplicate transaction defect | [`workflow-bug-fix`](../.agents/skills/workflow-bug-fix/SKILL.md) | Coordinate reproduction, causal investigation, smallest corrective child patch and regression proof. |
| Simplify a stateful service | [`workflow-refactoring`](../.agents/skills/workflow-refactoring/SKILL.md) | Coordinate behavior-preserving reductions in complexity and maintenance cost. |
| Explain how requests are authenticated | [`workflow-investigation`](../.agents/skills/workflow-investigation/SKILL.md) | Explain how or why software behaves using source, history and independently gathered evidence. |
| Review a change for regressions | [`workflow-review`](../.agents/skills/workflow-review/SKILL.md) | Coordinate read-only evidence-based review of an identified design or diff. |
| Add negative cases to an existing test suite | [`workflow-testing`](../.agents/skills/workflow-testing/SKILL.md) | Coordinate additions or improvements to tests that detect behavior regressions. |
| Update API documentation | [`workflow-documentation`](../.agents/skills/workflow-documentation/SKILL.md) | Coordinate accurate, scoped documentation or technical-writing work. |
| Reduce measured query latency | [`workflow-performance`](../.agents/skills/workflow-performance/SKILL.md) | Coordinate measured optimization based on an agreed workload and correctness bar. |
| Assess an authorization boundary | [`workflow-security`](../.agents/skills/workflow-security/SKILL.md) | Coordinate authorized security assessment or narrow remediation with independent negative testing. |
| Upgrade an internal API and its callers | [`workflow-migration`](../.agents/skills/workflow-migration/SKILL.md) | Coordinate dependency, API, data or platform migrations in recoverable verified units. |
| Coordinate several related deliverables | [`workflow-autonomous`](../.agents/skills/workflow-autonomous/SKILL.md) | Coordinate a bounded multi-phase program of child-owned tasks and evidence-based milestones. |
| Prepare an authorized PR | [`workflow-delivery`](../.agents/skills/workflow-delivery/SKILL.md) | Coordinate authorized branch, PR, CI and integration actions through dedicated children. |
| Resume an interrupted task | [`workflow-recovery`](../.agents/skills/workflow-recovery/SKILL.md) | Pause, resume or recover actual session state without duplicate writes or stale authority. |
| Compare two viable data models | [`workflow-experiment`](../.agents/skills/workflow-experiment/SKILL.md) | Comparative mode: compare materially different approaches with equivalent baselines and criteria. |
| Determine whether a library supports a needed operation | [`workflow-experiment`](../.agents/skills/workflow-experiment/SKILL.md) | Focused mode: run one small isolated probe to resolve a specific uncertainty. |
| Inspect several independent subsystems | [`workflow-swarm`](../.agents/skills/workflow-swarm/SKILL.md) | Coordinate independent parallel investigations, reviews or disjoint implementation lanes. |
| Compare two versions of agent instructions | [`workflow-evaluation`](../.agents/skills/workflow-evaluation/SKILL.md) | Evaluate skill or agent effectiveness with controlled tasks, common scoring and actual traces. |
| Prevent a repeated scope violation | [`workflow-improvement`](../.agents/skills/workflow-improvement/SKILL.md) | Convert recurring agent mistakes into durable, scoped safeguards and skill improvements. |

## Example: small fix

The lead restates the problem and smallest plausible correction, inspects evidence, assigns one writing child, audits the resulting diff and verifies the original behavior. It does not create a PR unless authorized.

## Example: complex feature

The lead establishes domain shape and dependencies, delegates isolated independent units, uses separate review and proof for consequential behavior, and assigns a child to integrate accepted artifacts. It reports the final verified state and limitations.
