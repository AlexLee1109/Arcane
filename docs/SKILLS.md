# Skill reference

Each skill is a separate instruction document. The lead reads relevant instructions in full, passes the required worker contract and scoped specialist instructions to actual child sessions, and retains the orchestration boundary. Skills do not grant tool permissions.

| Skill | Responsibility |
|---|---|
| [`engineering-lead`](../.agents/skills/engineering-lead/SKILL.md) | Single entry point for software engineering: restate intent, choose the smallest sufficient change, coordinate native child sessions, verify evidence and control delivery. Never implement. |
| [`in-your-own-words`](../.agents/skills/in-your-own-words/SKILL.md) | Restate the outcome, smallest sufficient scope, invariants and acceptance evidence before engineering work. |
| [`worker-contract`](../.agents/skills/worker-contract/SKILL.md) | Shared execution and evidence contract for every native child session; enforce scoped ownership and permissions. |
| [`session-control`](../.agents/skills/session-control/SKILL.md) | Coordinate native child creation, messaging, status, cancellation, ownership and bounded recovery. |
| [`decision-log`](../.agents/skills/decision-log/SKILL.md) | Maintain compact durable task decisions and evidence for extended or multi-session work. |
| [`workflow-feature`](../.agents/skills/workflow-feature/SKILL.md) | Coordinate delivery of requested behavior through minimal design, child implementation and observable acceptance. |
| [`workflow-bug-fix`](../.agents/skills/workflow-bug-fix/SKILL.md) | Coordinate reproduction, causal investigation, smallest corrective child patch and regression proof. |
| [`workflow-refactoring`](../.agents/skills/workflow-refactoring/SKILL.md) | Coordinate behavior-preserving reductions in complexity and maintenance cost. |
| [`workflow-investigation`](../.agents/skills/workflow-investigation/SKILL.md) | Explain how or why software behaves using source, history and independently gathered evidence. |
| [`workflow-review`](../.agents/skills/workflow-review/SKILL.md) | Coordinate read-only evidence-based review of an identified design or diff. |
| [`workflow-testing`](../.agents/skills/workflow-testing/SKILL.md) | Coordinate additions or improvements to tests that detect behavior regressions. |
| [`workflow-documentation`](../.agents/skills/workflow-documentation/SKILL.md) | Coordinate accurate, scoped documentation or technical-writing work. |
| [`workflow-performance`](../.agents/skills/workflow-performance/SKILL.md) | Coordinate measured optimization based on an agreed workload and correctness bar. |
| [`workflow-security`](../.agents/skills/workflow-security/SKILL.md) | Coordinate authorized security assessment or narrow remediation with independent negative testing. |
| [`workflow-migration`](../.agents/skills/workflow-migration/SKILL.md) | Coordinate dependency, API, data or platform migrations in recoverable verified units. |
| [`workflow-autonomous`](../.agents/skills/workflow-autonomous/SKILL.md) | Coordinate a bounded multi-phase program of child-owned tasks and evidence-based milestones. |
| [`workflow-delivery`](../.agents/skills/workflow-delivery/SKILL.md) | Coordinate authorized branch, PR, CI and integration actions through dedicated children. |
| [`workflow-recovery`](../.agents/skills/workflow-recovery/SKILL.md) | Pause, resume or recover actual session state without duplicate writes or stale authority. |
| [`workflow-experiment`](../.agents/skills/workflow-experiment/SKILL.md) | Resolve technical uncertainty through a small isolated child experiment or compare materially different approaches using common evidence. |
| [`workflow-swarm`](../.agents/skills/workflow-swarm/SKILL.md) | Coordinate independent parallel investigations, reviews or disjoint implementation lanes. |
| [`workflow-evaluation`](../.agents/skills/workflow-evaluation/SKILL.md) | Evaluate skill or agent effectiveness with controlled tasks, common scoring and actual traces. |
| [`workflow-improvement`](../.agents/skills/workflow-improvement/SKILL.md) | Convert recurring agent mistakes into durable, scoped safeguards and skill improvements. |
| [`build`](../.agents/skills/build/SKILL.md) | Implement an authorized change through explicit assumptions, minimal scope, precise edits and observable tests. |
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

## Child brief and completion

A brief contains goal, intent revision, minimum scope, non-goals, exact base, ownership, permitted effects, dependencies, acceptance checks, expected evidence and stop conditions. A completion report includes actual session/task identity, artifact identity, changed paths, executed checks and results, limitations, and ownership release. The lead audits evidence instead of trusting a completion label.
