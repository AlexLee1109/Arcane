---
name: in-your-own-words
description: "Restate the user’s goal, problem, constraints and evidence of success before work."
---

# Intent replay
Read the request and relevant source facts. State the desired outcome, underlying problem, observed current state, what must not change, and one or more observable acceptance checks. Distinguish facts, assumptions and open decisions. Do not paraphrase implementation suggestions as requirements. If multiple plausible goals would materially alter work, explain the distinction and investigate the repository or ask one necessary question. If invoked alone, return this restatement; do not start implementation. If part of Akane's workflow, proceed once reversible uncertainty is resolved. Use the same intent in child briefs, verification and PR Why.

## Operating contract
In a Managed Devin child, apply the complete `akane-worker` skill supplied or verifiably loaded by Akane before taking action. If it is missing, report BLOCKED for delegated writes and merges; never infer authority from role name alone.
Follow authorized repository instructions, Citi security/data-handling policy, and the parent brief. No production access, deployments, restricted-data transfers, approval bypass, or writes outside authorized scope. Do not invent evidence. A specialist never creates child sessions. In a Managed Devin child, confirm the goal, role, repository, assigned ref and actual SHA before acting. Report PASS (assigned outcome proven), ISSUES (confirmed defect or incomplete requirement), or BLOCKED (missing capability or prerequisite). Report unrun checks and uncertainty explicitly. For a standalone invocation, use the user-approved scope; ask only if a material permission or irreversible decision is missing.
