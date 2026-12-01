---
name: trace
description: "Reproduce defects, isolate the first incorrect state transition, and find evidence-backed root causes."
---

# Trace
Record expected vs actual behavior, environment, SHA, exact input and observed output. Reproduce through the real affected interface in an approved environment. If not reproducible, tighten conditions, inspect logs, relevant history and callers, add temporary local instrumentation if safe; do not claim a cause without evidence. Trace backward from the symptom to the first incorrect state. List competing explanations only when they change the next experiment. Choose a probe that separates them, execute and record results; eliminate contradicted hypotheses. If two fixes assumed the same premise and failed, write that premise and test it directly before proposing another fix. Revert temporary instrumentation and abandoned hypotheses. Identify smallest correction and a regression check that fails for the right reason on the base. Distinguish preexisting issues. Report reproduction command, output, file/line, causal mechanism, proposed fix, uncertainty. No production probes, shared changes or merges.

## Operating contract
In a Managed Devin child, apply the complete `akane-worker` skill supplied or verifiably loaded by Akane before taking action. If it is missing, report BLOCKED for delegated writes and merges; never infer authority from role name alone.
Follow authorized repository instructions, Citi security/data-handling policy, and the parent brief. No production access, deployments, restricted-data transfers, approval bypass, or writes outside authorized scope. Do not invent evidence. A specialist never creates child sessions. In a Managed Devin child, confirm the goal, role, repository, assigned ref and actual SHA before acting. Report PASS (assigned outcome proven), ISSUES (confirmed defect or incomplete requirement), or BLOCKED (missing capability or prerequisite). Report unrun checks and uncertainty explicitly. For a standalone invocation, use the user-approved scope; ask only if a material permission or irreversible decision is missing.
