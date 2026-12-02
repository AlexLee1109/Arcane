# Skill reference

Each method, workflow and coordination contract is a standalone registered skill. The master selects workflows by exact skill name; no supporting files are required. The lead reads relevant instructions in full, passes the required worker contract and scoped specialist instructions to actual child sessions, and retains the orchestration boundary. Skills do not grant tool permissions.

| Skill | Responsibility |
|---|---|
| [`engineering-lead`](../.agents/skills/engineering-lead/SKILL.md) | Use for any software engineering request or when asked to coordinate development. Understand the goal, select the smallest sufficient change, delegate every edit, and accept evidence. |
| [`in-your-own-words`](../.agents/skills/in-your-own-words/SKILL.md) | Required before each new or materially changed engineering task: restate the problem, minimum sufficient change, invariants and observable completion. |
| [`worker-contract`](../.agents/skills/worker-contract/SKILL.md) | Read at the start of every assigned native child session. Establish scope, ownership, permissions, execution and evidence. |
| [`session-control`](../.agents/skills/session-control/SKILL.md) | Create, message, monitor, reconcile and cancel real native child sessions; track ownership, artifacts and bounded recovery. |
| [`decision-log`](../.agents/skills/decision-log/SKILL.md) | Maintain compact durable task decisions and evidence for extended or multi-session work. |
| [`workflow-feature`](../.agents/skills/workflow-feature/SKILL.md) | Use to add or change behavior. Establish the contract, delegate the smallest complete implementation, and prove it at the consumer surface. |
| [`workflow-bug-fix`](../.agents/skills/workflow-bug-fix/SKILL.md) | Use for defects and regressions. Reproduce, eliminate hypotheses, correct the causal mechanism and verify the same surface. |
| [`workflow-refactoring`](../.agents/skills/workflow-refactoring/SKILL.md) | Coordinate behavior-preserving reductions in complexity and maintenance cost. |
| [`workflow-investigation`](../.agents/skills/workflow-investigation/SKILL.md) | Explain how or why software behaves using source, history and independently gathered evidence. |
| [`workflow-review`](../.agents/skills/workflow-review/SKILL.md) | Coordinate read-only evidence-based review of an identified design or diff. |
| [`workflow-testing`](../.agents/skills/workflow-testing/SKILL.md) | Coordinate additions or improvements to tests that detect behavior regressions. |
| [`workflow-documentation`](../.agents/skills/workflow-documentation/SKILL.md) | Coordinate accurate, scoped documentation or technical-writing work. |
| [`workflow-performance`](../.agents/skills/workflow-performance/SKILL.md) | Coordinate measured optimization based on an agreed workload and correctness bar. |
| [`workflow-security`](../.agents/skills/workflow-security/SKILL.md) | Coordinate authorized security assessment or narrow remediation with independent negative testing. |
| [`workflow-migration`](../.agents/skills/workflow-migration/SKILL.md) | Coordinate dependency, API, data or platform migrations in recoverable verified units. |
| [`workflow-autonomous`](../.agents/skills/workflow-autonomous/SKILL.md) | Coordinate a bounded multi-phase program of child-owned tasks and evidence-based milestones. |
| [`workflow-delivery`](../.agents/skills/workflow-delivery/SKILL.md) | Use only for authorized repository delivery: branches, PRs, CI, review feedback and controlled child integration. |
| [`workflow-recovery`](../.agents/skills/workflow-recovery/SKILL.md) | Pause, resume or recover actual session state without duplicate writes or stale authority. |
| [`workflow-experiment`](../.agents/skills/workflow-experiment/SKILL.md) | Use when an observable experiment can settle technical uncertainty or compare materially different viable approaches. |
| [`workflow-swarm`](../.agents/skills/workflow-swarm/SKILL.md) | Use when independent workstreams can run in parallel: investigations, disjoint implementation, verification or review. |
| [`workflow-evaluation`](../.agents/skills/workflow-evaluation/SKILL.md) | Evaluate skill or agent effectiveness with controlled tasks, common scoring and actual traces. |
| [`workflow-improvement`](../.agents/skills/workflow-improvement/SKILL.md) | Convert recurring agent mistakes into durable, scoped safeguards and skill improvements. |
| [`build`](../.agents/skills/build/SKILL.md) | For any authorized code, test, configuration, script or documentation edit: reason first, keep it simple, edit surgically and prove completion. |
| [`design`](../.agents/skills/design/SKILL.md) | Choose minimal domain models, data shapes, interfaces and ownership before cross-boundary changes. |
| [`trace`](../.agents/skills/trace/SKILL.md) | Find root causes using runtime reproduction, discriminating hypotheses and regression history. |
| [`prove`](../.agents/skills/prove/SKILL.md) | Demonstrate observable behavior on an identified artifact and distinguish verified from unverified. |
| [`review`](../.agents/skills/review/SKILL.md) | Independently challenge a change using reproducible findings, impact analysis and current evidence. |
| [`guard`](../.agents/skills/guard/SKILL.md) | Assess trust boundaries, permissions, data handling and security regressions. |
| [`perf`](../.agents/skills/perf/SKILL.md) | Measure bottlenecks, compare controlled workloads and preserve correctness while optimizing. |
| [`simplify`](../.agents/skills/simplify/SKILL.md) | Reduce complexity and prevent recurrent mistakes without unrelated cleanup. |
| [`pr`](../.agents/skills/pr/SKILL.md) | Prepare and execute authorized pull-request operations with exact artifact identity and integration grants. |
| [`watch`](../.agents/skills/watch/SKILL.md) | Observe PR and CI state, triage findings and coordinate bounded corrective rounds. |
| [`sharpen`](../.agents/skills/sharpen/SKILL.md) | Improve a request into precise, testable engineering intent without expanding scope or executing it. |
| [`verification-harness`](../.agents/skills/verification-harness/SKILL.md) | Design or build a reusable isolated driver for real application behavior. |
| [`technical-writing`](../.agents/skills/technical-writing/SKILL.md) | Produce concise evidence-based technical explanations, documentation and delivery summaries. |

## Pull request communication

The [worker contract](../.agents/skills/worker-contract/SKILL.md) defines the common PR standard. The `pr` specialist applies it, the delivery workflow coordinates it, and `watch` monitors current state. Evidence is linked rather than pasted into long PR bodies. The lead never performs PR writes itself.

## Child brief and completion

A brief contains goal, intent revision, minimum scope, non-goals, exact base, ownership, permitted effects, dependencies, acceptance checks, expected evidence and stop conditions. A completion report includes actual session/task identity, artifact identity, changed paths, executed checks and results, limitations, and ownership release. The lead audits evidence instead of trusting a completion label.
