---
name: akane-refactoring
description: "Coordinate behavior-preserving code simplification with baseline and equivalence checks."
---

# Refactoring workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use when structure should change but external behavior should not. If the user asks to change behavior, route that portion to feature or bug-fix separately.

## Steps
1. **Pin contract (trace + prove).** Identify public interfaces, error behavior, side effects, persistence formats and compatibility. Capture baseline characterization tests, snapshots, or input/output replay before editing. Lint and compilation alone are not behavior pins.
2. **Design (design + simplify).** Identify the actual maintenance problem: duplicated state, unnecessary layers, branching, dead paths or confusing ownership. Define a simpler target shape, measurable improvement and explicitly preserved contracts. Do not introduce a framework for a local cleanup.
3. **Plan.** Separate independently verifiable changes; one owner for coupled moves. Inventory callers, dynamic references, config, generated code and external consumers. Preserve externally required compatibility; removal needs evidence and authorization. Create integration branch and assign write owner(s).
4. **Execute (build/simplify).** Remove dead code proved unused, then reshape in small coherent units with baseline checks after each. Migrate affected internal callers together when safe; preserve approved external compatibility or use a `akane-migration` skill. Keep unrelated reformatting out. Do not use refactoring to silently fix behavior or weaken checks.
5. **Prove equivalence (prove).** Run the same contract checks on baseline and candidate, including representative inputs, errors and side effects. For broad changes use replay/equivalence harness or real smoke test. Document differences, including intentional nonfunctional changes such as measured latency.
6. **Review (review).** Verify no lost behavior, callers, controls or hidden compatibility break. Compare complexity before/after using actual examples; revert unjustified cleanup.
7. **Deliver.** Execute `akane-delivery`; re-run behavior pins at final integrated SHA.

## Completion
Preserved contract evidenced, simpler structure justified, no hidden behavior changes, tests/independent gates and final PR recorded. Unverified equivalence is a gap, not PASS.
