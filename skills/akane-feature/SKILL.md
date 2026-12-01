---
name: akane-feature
description: "Coordinate new or changed functionality from requirements and design through independent verification and delivery."
---

# Feature development workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use for new or changed behavior, APIs, UI, automation, integrations and new tests that introduce a requested capability. Do not use a refactor label to hide behavior changes.

## Steps
1. **Frame (in-your-own-words).** State user outcome, inputs, observable output, negative cases, constraints and explicit non-goals. Trace current entry points, callers, persistence, contracts and existing tests. If a decision is reversible and testable, run a small probe; escalate only material unresolved product/permission decisions.
2. **Design (design).** Name data shape, invariants, ownership, interfaces, error semantics and compatibility before logic. Compare plausible designs for cross-boundary work; prefer the one with fewer invalid states, owners and moving parts. For novel or contested designs, use isolated read-only probes/prototypes; do not ship experiments. For a small local change, document why no separate design session is needed.
3. **Plan/delegate.** List prerequisites, contracts, independent slices, shared resources and completion checks. Keep tightly coupled work with one owner. Create integration branch before write children. Launch build children for meaningful implementation using the shared worker contract, exact base SHA, ownership and expected PR target. Run independent work concurrently where supported.
4. **Build (build).** Establish behavior tests, implement smallest complete solution, validate at boundaries, preserve existing consumers and remove only newly obsolete code. Run targeted tests for normal/error/edge paths and relevant concurrency or retry cases. Report code-ready SHA and child PR.
5. **Verify (prove + review).** Fresh independent sessions inspect the exact code-ready head and exercise the real interface where feasible. Include guard for trust boundaries and perf for material performance risk. Review downstream behavior, invalid states and failure modes. Resolve confirmed findings through owning child and invalidate stale verdicts/grants after changes.
6. **Deliver.** Execute `akane-delivery`; verify the integrated commit, including interactions across slices. Do not merge final PR.

## Completion
Acceptance criteria evidenced, contracts satisfied, independent gates appropriate to risk passed at current heads, approved child PRs integrated, final PR open or clearly blocked/draft. Report user-visible behavior, choices and evidence, not lines written.
