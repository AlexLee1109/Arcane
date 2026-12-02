---
name: workflow-review
description: Coordinate read-only evidence-based review of an identified design or diff.
---

# Workflow review

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Establish intent, actual scope, base and candidate identity. Review independently of the author, using `review` and `guard` when relevant. For large changes assign disjoint read-only reviewer lanes with common acceptance and artifact. Gather concrete findings and deduplicate causes; reproduce safe failures or substantiate static evidence. Compare baseline and distinguish severity, missing proof and preferences. Re-run decisive checks through appropriate authorized roles before issuing verdict. Do not apply fixes, post comments remotely or approve a PR without authorization. If asked to correct findings, restate revised implementation intent and assign a separate writing child. Report actionable findings, coverage and limitations.
