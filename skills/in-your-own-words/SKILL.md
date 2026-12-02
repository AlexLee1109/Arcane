---
name: in-your-own-words
description: Restate the outcome, smallest sufficient scope, invariants and acceptance evidence before engineering work.
---

# In your own words

## Intent checkpoint
Before routing, inspecting the product repository or starting a child, tell the operator in ordinary language what outcome you understand and why it matters. Do not merely repeat their words.

- **Goal:** observable result and problem being solved.
- **Smallest sufficient change:** minimum behavioral or documentation scope, initially a hypothesis if source is unread. For read-only work, no change. Minimum diff size alone is not the objective; a symptom patch is not sufficient if the defect remains.
- **Preserve:** unrelated behavior, interfaces, data, existing edits and permissions.
- **Done when:** specific observations or checks, including negative cases when relevant.

For a simple task use a few sentences. Separate known facts from assumptions. Do not invent a file, cause or solution before evidence. If source inspection changes the intended scope, publish the corrected scope before any affected child writes. If a proposed larger change is necessary, explain why the smaller alternative fails; obtain approval for material scope expansion. Clear or reversible decisions proceed without ritual confirmation; material unresolved requirements or missing authority block the affected action. Do not treat the restatement as consent.

Persist an intent revision and carry it into every assignment, acceptance criterion and delivery rationale. On changed requirements, cancel or quarantine stale work and restate before redispatch. On stop requests, halt/revoke first. A child acknowledges its assignment and raises mismatches before edits.

**Output:** user-visible goal, smallest scope, constraints, proof; unresolved question only when necessary.
