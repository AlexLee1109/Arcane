# Engineering Agent Skills

A general-purpose engineering orchestration framework for AI coding agents. The lead coordinates software work; native child sessions execute all changes. One entry point selects the relevant workflow and engineering methods according to intent, risk and available capabilities.

## Operating model

```mermaid
flowchart TD
    A[User request] --> B[Lead: restate goal and smallest sufficient change]
    B --> C[Select workflow and establish acceptance]
    C --> D{Read-only task?}
    D -->|Yes| E[Inspect or delegate analysis]
    D -->|No| F[Assign real child with scoped ownership]
    F --> G[Child implements and checks]
    G --> H[Lead audits evidence and coordinates independent verification]
    H -->|Correction needed| F
    H -->|Accepted| I[Child hands off or performs authorized delivery]
    E --> J[Report evidence and limitations]
    I --> J
```

The lead never codes, including tests, scripts, prototypes, documentation files or merge-conflict resolutions. A single child is enough for a small change. Parallelism is used only for independent work with isolated ownership. If native child execution or safe handoff is unavailable, implementation is blocked rather than performed by the lead.

## Engineering approach

Every new task begins with an explicit restatement of the outcome, minimum sufficient scope, preserved behavior and observable completion checks. The minimum change is not necessarily the shortest patch; it must solve the actual problem. Clear authorized tasks proceed without ritual confirmation. Material ambiguity or missing permission blocks affected actions.

Implementation children establish facts before editing, avoid speculative abstractions, keep diffs focused and verify each coherent unit. Reviews are evidence-based; consequential changes require separate verification. Repository operations follow the user's scope and existing protections. Local changes do not imply remote writes. The final target PR is never automatically merged.

## Skill catalog

35 independently described skills: 5 core coordination skills, 17 workflows and 13 specialists. Only the relevant procedures are loaded for a task.

### Core coordination

| Skill | Responsibility |
|---|---|
| [`engineering-lead`](.agents/skills/engineering-lead/SKILL.md) | Single entry point for software engineering: restate intent, choose the smallest sufficient change, coordinate native child sessions, verify evidence and control delivery. Never implement. |
| [`in-your-own-words`](.agents/skills/in-your-own-words/SKILL.md) | Restate the outcome, smallest sufficient scope, invariants and acceptance evidence before engineering work. |
| [`worker-contract`](.agents/skills/worker-contract/SKILL.md) | Shared execution and evidence contract for every native child session; enforce scoped ownership and permissions. |
| [`session-control`](.agents/skills/session-control/SKILL.md) | Coordinate native child creation, messaging, status, cancellation, ownership and bounded recovery. |
| [`decision-log`](.agents/skills/decision-log/SKILL.md) | Maintain compact durable task decisions and evidence for extended or multi-session work. |

### Workflows

| Skill | Responsibility |
|---|---|
| [`workflow-feature`](.agents/skills/workflow-feature/SKILL.md) | Coordinate delivery of requested behavior through minimal design, child implementation and observable acceptance. |
| [`workflow-bug-fix`](.agents/skills/workflow-bug-fix/SKILL.md) | Coordinate reproduction, causal investigation, smallest corrective child patch and regression proof. |
| [`workflow-refactoring`](.agents/skills/workflow-refactoring/SKILL.md) | Coordinate behavior-preserving reductions in complexity and maintenance cost. |
| [`workflow-investigation`](.agents/skills/workflow-investigation/SKILL.md) | Explain how or why software behaves using source, history and independently gathered evidence. |
| [`workflow-review`](.agents/skills/workflow-review/SKILL.md) | Coordinate read-only evidence-based review of an identified design or diff. |
| [`workflow-testing`](.agents/skills/workflow-testing/SKILL.md) | Coordinate additions or improvements to tests that detect behavior regressions. |
| [`workflow-documentation`](.agents/skills/workflow-documentation/SKILL.md) | Coordinate accurate, scoped documentation or technical-writing work. |
| [`workflow-performance`](.agents/skills/workflow-performance/SKILL.md) | Coordinate measured optimization based on an agreed workload and correctness bar. |
| [`workflow-security`](.agents/skills/workflow-security/SKILL.md) | Coordinate authorized security assessment or narrow remediation with independent negative testing. |
| [`workflow-migration`](.agents/skills/workflow-migration/SKILL.md) | Coordinate dependency, API, data or platform migrations in recoverable verified units. |
| [`workflow-autonomous`](.agents/skills/workflow-autonomous/SKILL.md) | Coordinate a bounded multi-phase program of child-owned tasks and evidence-based milestones. |
| [`workflow-delivery`](.agents/skills/workflow-delivery/SKILL.md) | Coordinate authorized branch, PR, CI and integration actions through dedicated children. |
| [`workflow-recovery`](.agents/skills/workflow-recovery/SKILL.md) | Pause, resume or recover actual session state without duplicate writes or stale authority. |
| [`workflow-experiment`](.agents/skills/workflow-experiment/SKILL.md) | Resolve technical uncertainty through a small isolated child experiment or compare materially different approaches using common evidence. |
| [`workflow-swarm`](.agents/skills/workflow-swarm/SKILL.md) | Coordinate independent parallel investigations, reviews or disjoint implementation lanes. |
| [`workflow-evaluation`](.agents/skills/workflow-evaluation/SKILL.md) | Evaluate skill or agent effectiveness with controlled tasks, common scoring and actual traces. |
| [`workflow-improvement`](.agents/skills/workflow-improvement/SKILL.md) | Convert recurring agent mistakes into durable, scoped safeguards and skill improvements. |

### Specialists

| Skill | Responsibility |
|---|---|
| [`build`](.agents/skills/build/SKILL.md) | Implement an authorized change through explicit assumptions, minimal scope, precise edits and observable tests. |
| [`design`](.agents/skills/design/SKILL.md) | Choose minimal domain models, data shapes, interfaces and ownership before cross-boundary changes. |
| [`trace`](.agents/skills/trace/SKILL.md) | Find root causes using runtime reproduction, discriminating hypotheses and regression history. |
| [`prove`](.agents/skills/prove/SKILL.md) | Demonstrate observable behavior on an identified artifact and distinguish verified from unverified. |
| [`review`](.agents/skills/review/SKILL.md) | Independently challenge a change using reproducible findings, impact analysis and current evidence. |
| [`guard`](.agents/skills/guard/SKILL.md) | Assess trust boundaries, permissions, data handling and security regressions. |
| [`perf`](.agents/skills/perf/SKILL.md) | Measure bottlenecks, compare controlled workloads and preserve correctness while optimizing. |
| [`simplify`](.agents/skills/simplify/SKILL.md) | Reduce complexity and prevent recurrent mistakes without unrelated cleanup. |
| [`pr`](.agents/skills/pr/SKILL.md) | Prepare and execute authorized pull-request operations with exact artifact identity and integration grants. |
| [`watch`](.agents/skills/watch/SKILL.md) | Observe PR and CI state, triage findings and coordinate bounded corrective rounds. |
| [`sharpen`](.agents/skills/sharpen/SKILL.md) | Improve a request into precise, testable engineering intent without expanding scope or executing it. |
| [`verification-harness`](.agents/skills/verification-harness/SKILL.md) | Design or build a reusable isolated driver for real application behavior. |
| [`technical-writing`](.agents/skills/technical-writing/SKILL.md) | Produce concise evidence-based technical explanations, documentation and delivery summaries. |

## Further reading

- [Architecture and responsibilities](docs/README.md)
- [Workflow examples and selection](docs/WORKFLOWS.md)
- [Skill reference and dispatch contracts](docs/SKILLS.md)
- [Behavioral acceptance scenarios](TESTS.md)
- [Validation status](VALIDATION.md)

Native capabilities and permissions vary by host. These are operating instructions, not a runtime enforcement mechanism or a claim of successful live integration.
