# Engineering Agent Skills

A general-purpose engineering orchestration framework for AI coding agents. The lead coordinates software work; native child sessions execute all changes. One entry point selects the relevant playbook and engineering methods according to intent, risk and available capabilities.

## Operating model

```mermaid
flowchart TD
    A[User request] --> B[Lead: restate goal and smallest sufficient change]
    B --> C[Select playbook and establish acceptance]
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

## Pull request standard

Authorized pull requests are opened ready for review by default. Titles use `type(scope): subject`. Bodies are limited to 40 lines with ordered `##` sections: **Why**, **What changed**, **Scope**, **Tradeoffs**, **Blast Radius**, and **Verification**. Empty sections are omitted; detailed evidence belongs in linked, authorized files or comments. Required repository templates and approval policies take precedence. The child owns its PR; the lead audits the result and assigns any corrections.

## Repository organization

The master owns the playbook references; specialists remain reusable. The lead reads the selected playbook and passes child-specific instructions with the brief. The playbook files are not separate discoverable skills. If a host exposes only registered skill text rather than repository files, reference access must be established before use.

```text
.agents/skills/
  engineering-lead/
    SKILL.md
    worker.md
    references/
      session-control.md
      decision-log.md
    playbooks/
      feature.md
      bug-fix.md
      experiment.md
      swarm.md
      ...
  in-your-own-words/SKILL.md
  build/SKILL.md
  design/SKILL.md
  prove/SKILL.md
  ...
```

## Skill catalog

35 instruction documents: 15 discoverable skills (including the master and intent skill), 17 bundled playbooks, one shared worker contract, and two coordination references. Only the relevant procedures are loaded for a task.

### Core coordination

| Component | Responsibility |
|---|---|
| [`engineering-lead`](.agents/skills/engineering-lead/SKILL.md) | Use for any software engineering request or when asked to coordinate development. Understand the goal, select the smallest sufficient change, delegate every edit, and accept evidence. |
| [`in-your-own-words`](.agents/skills/in-your-own-words/SKILL.md) | Required before each new or materially changed engineering task: restate the problem, minimum sufficient change, invariants and observable completion. |
| [`worker-contract`](.agents/skills/engineering-lead/worker.md) | Read at the start of every assigned native child session. Establish scope, ownership, permissions, execution and evidence. |
| [`session-control`](.agents/skills/engineering-lead/references/session-control.md) | Create, message, monitor, reconcile and cancel real native child sessions; track ownership, artifacts and bounded recovery. |
| [`decision-log`](.agents/skills/engineering-lead/references/decision-log.md) | Maintain compact durable task decisions and evidence for extended or multi-session work. |

### Playbooks

| Playbook | Responsibility |
|---|---|
| [`playbook-feature`](.agents/skills/engineering-lead/playbooks/feature.md) | Use to add or change behavior. Establish the contract, delegate the smallest complete implementation, and prove it at the consumer surface. |
| [`playbook-bug-fix`](.agents/skills/engineering-lead/playbooks/bug-fix.md) | Use for defects and regressions. Reproduce, eliminate hypotheses, correct the causal mechanism and verify the same surface. |
| [`playbook-refactoring`](.agents/skills/engineering-lead/playbooks/refactoring.md) | Coordinate behavior-preserving reductions in complexity and maintenance cost. |
| [`playbook-investigation`](.agents/skills/engineering-lead/playbooks/investigation.md) | Explain how or why software behaves using source, history and independently gathered evidence. |
| [`playbook-review`](.agents/skills/engineering-lead/playbooks/review.md) | Coordinate read-only evidence-based review of an identified design or diff. |
| [`playbook-testing`](.agents/skills/engineering-lead/playbooks/testing.md) | Coordinate additions or improvements to tests that detect behavior regressions. |
| [`playbook-documentation`](.agents/skills/engineering-lead/playbooks/documentation.md) | Coordinate accurate, scoped documentation or technical-writing work. |
| [`playbook-performance`](.agents/skills/engineering-lead/playbooks/performance.md) | Coordinate measured optimization based on an agreed workload and correctness bar. |
| [`playbook-security`](.agents/skills/engineering-lead/playbooks/security.md) | Coordinate authorized security assessment or narrow remediation with independent negative testing. |
| [`playbook-migration`](.agents/skills/engineering-lead/playbooks/migration.md) | Coordinate dependency, API, data or platform migrations in recoverable verified units. |
| [`playbook-autonomous`](.agents/skills/engineering-lead/playbooks/autonomous.md) | Coordinate a bounded multi-phase program of child-owned tasks and evidence-based milestones. |
| [`playbook-delivery`](.agents/skills/engineering-lead/playbooks/delivery.md) | Use only for authorized repository delivery: branches, PRs, CI, review feedback and controlled child integration. |
| [`playbook-recovery`](.agents/skills/engineering-lead/playbooks/recovery.md) | Pause, resume or recover actual session state without duplicate writes or stale authority. |
| [`playbook-experiment`](.agents/skills/engineering-lead/playbooks/experiment.md) | Use when an observable experiment can settle technical uncertainty or compare materially different viable approaches. |
| [`playbook-swarm`](.agents/skills/engineering-lead/playbooks/swarm.md) | Use when independent workstreams can run in parallel: investigations, disjoint implementation, verification or review. |
| [`playbook-evaluation`](.agents/skills/engineering-lead/playbooks/evaluation.md) | Evaluate skill or agent effectiveness with controlled tasks, common scoring and actual traces. |
| [`playbook-improvement`](.agents/skills/engineering-lead/playbooks/improvement.md) | Convert recurring agent mistakes into durable, scoped safeguards and skill improvements. |

### Specialists

| Skill | Responsibility |
|---|---|
| [`build`](.agents/skills/build/SKILL.md) | For any authorized code, test, configuration, script or documentation edit: reason first, keep it simple, edit surgically and prove completion. |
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
- [Playbook examples and selection](docs/PLAYBOOKS.md)
- [Skill reference and dispatch contracts](docs/SKILLS.md)
- [Behavioral acceptance scenarios](TESTS.md)
- [Validation status](VALIDATION.md)

Native capabilities and permissions vary by host. These are operating instructions, not a runtime enforcement mechanism or a claim of successful live integration.
