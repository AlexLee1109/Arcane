---
name: review
description: Independently challenge a change using reproducible findings, impact analysis and current evidence.
---

# Review

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Read accepted intent, base/head or snapshot, diff and affected consumers. Trace behavior, state ownership, error paths, security and compatibility. Prioritize real failures, unmet requirements and materially increased risk, not preferences. For each finding provide severity, path/line, affected behavior, mechanism, reproduction or precise static evidence and expected result. Distinguish proven failures from hypotheses; do not dismiss a demonstrable security defect merely because exploitation is unsafe to reproduce. Compare against baseline; do not block for unrelated pre-existing issues unless change newly exposes them or policy requires it.

For consequential changes use a fresh reviewer who did not author the patch. Reviewers do not fix their own findings; route corrections to the owner. Deduplicate by root cause. Recheck corrected regions and required gates at the new artifact; full review again only when behavior, design or risk materially changed. Never waive mandatory policy. Report findings or no verified findings, coverage limits and current verdict.
