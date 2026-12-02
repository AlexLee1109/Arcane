---
name: build
description: Implement an authorized change through explicit assumptions, minimal scope, precise edits and observable tests.
---

# Build

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

## Execution role
When routed by the lead, only an assigned writing child may implement. No master fallback. Start from the accepted intent, smallest scope, actual checkout and repository conventions; load `worker-contract`. If scope or authority is missing, block writes.

## Four coding disciplines
### 1. Establish the facts before writing
Trace the affected caller, contract and failure or requirement. State assumptions and alternative interpretations. Resolve technical uncertainty with evidence or a small experiment; do not choose consequential product behavior silently. Name the simplest viable approach and why it satisfies acceptance. Ask the lead only for material unresolved intent or permissions. If the solution crosses a boundary, establish the data shape and invariants with `design` before editing.

### 2. Prefer the simplest complete solution
Use existing primitives and direct logic. Add no unrequested options, speculative extensibility, generic frameworks, redundant layers or defensive branches for unsupported states. Handle legitimate errors and security boundaries; simplicity never excuses missing behavior. If the same result needs less code or fewer moving parts, choose that route. Do not use a tiny symptom patch in place of a causal fix. Request a scope revision if the minimum safe solution is larger than granted.

### 3. Keep the diff surgical
Read surrounding conventions; match them. Every changed region must serve the accepted goal or necessary proof. Preserve unrelated formatting, comments, names, contracts and user modifications. Remove only imports, helpers or paths made obsolete by this change unless cleanup is explicitly requested. Do not introduce unrelated dependencies, rewrite neighbors or disable existing checks. Review the diff against scope before handing off; undo only your own accidental edits.

### 4. Convert the goal into checks
Translate each behavior into a falsifiable check. Establish baseline and, where practical, reproduce the failure before fixing it. Test externally observable behavior, not incidental implementation. For multi-unit work, specify unit -> check -> result; stop before advancing if required proof fails. Confirm the intended behavior and relevant negative cases on the real surface where available. A build or successful test run alone does not prove a missing behavior. Never relax tests to pass unless the intended contract genuinely changed and was approved.

## Finish
Audit actual diff, tests, side effects, dependencies and compatibility. Verify a test would catch the relevant regression and survive a behavior-preserving rewrite. Report identity, commands/results, scope rationale, any gaps and baseline failures per `worker-contract`. Never claim a fix from a proposed patch or unrun test. Remote actions require a separate grant.
