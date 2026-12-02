---
name: workflow-security
description: Coordinate authorized security assessment or narrow remediation with independent negative testing.
---

# Workflow security

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Define authorized assets, environments, threat model and non-goals. Route `guard` to read-only investigation/review roles; use safe fixtures and avoid production exploits, secrets or unapproved data transfers. Identify actual trust boundaries and prioritize issues by evidence and impact. For remediation only, assign a scoped child to correct the underlying authorization or validation problem; avoid broad rewrites unless justified and approved. Require independent verification of allowed and denied behavior and applicable policy gates at final identity. Keep sensitive findings in approved channels. For review-only tasks do not modify anything. Report confirmed issues, plausible risks, limitations and authorized next steps.
