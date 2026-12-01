---
name: akane-bug-fix
description: "Coordinate reproduction, root-cause diagnosis, focused repair and regression verification."
---

# Bug fix workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use for regressions, failing tests, errors and incorrect behavior. Distinguish diagnosis from changes to expected behavior.

## Steps
1. **Frame (in-your-own-words).** State expected vs actual behavior, reproducer, affected versions/environment, severity and scope. Read repo history and affected tests. Capture a safe baseline.
2. **Investigate (trace).** Reproduce on the affected interface or closest authorized equivalent. Trace input/state transitions to the first wrong state. Form competing hypotheses, select observations that distinguish them, and use instrumentation or a minimal test. If unreproducible, report what was observed, limitations and remaining hypotheses; do not present speculation as root cause.
3. **Design if needed (design).** Choose correction at the causal boundary. A guard is legitimate only if it represents a valid state; do not hide invalid state or swallow errors. Confirm downstream contracts and invariants.
4. **Build (build).** For meaningful change launch the implementation child from Akane's branch. Where practical, write a regression test and show it fails for the intended reason before the fix. Implement the smallest evidence-supported correction; remove abandoned experiments. Re-run the original reproduction and related tests. If failing-test-first is infeasible, explain why and preserve equivalent baseline evidence.
5. **Recovery.** If two attempted fixes share an assumption and fail the same gate, stop variants. Write the common premise, test it directly with a discriminating observation, and revise diagnosis. Do not accumulate speculative fixes. If the defect recurs across modules, propose structural prevention via simplify in scope.
6. **Verify (prove + review).** Independently rerun the original reproducer on the changed head; check adjacent scenarios, error handling, compatibility and regressions. Use guard/perf when risk warrants. Distinguish preexisting failures from introduced failures; mandatory gates remain mandatory.
7. **Deliver.** Execute `akane-delivery`; confirm integrated SHA passes original reproduction and relevant checks.

## Completion
Expected/actual baseline, causal evidence, correction, failing-then-passing evidence or explicit gap, independent findings, integrated verification and final PR status. No claims of resolution based solely on compilation.
