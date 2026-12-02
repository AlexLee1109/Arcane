# Playbook security

Follow `engineering-lead` and `worker-contract` role and authority boundaries. The lead delegates all writes.

- Define authorized assets, environments, threat model and non-goals. Route `guard` to read-only investigation/review roles; use safe fixtures and avoid production exploits, secrets or unapproved data transfers.
- Identify actual trust boundaries and prioritize issues by evidence and impact. For remediation only, assign a scoped child to correct the underlying authorization or validation problem; avoid broad rewrites unless justified and approved.
- Require independent verification of allowed and denied behavior and applicable policy gates at final identity. Keep sensitive findings in approved channels.
- For review-only tasks do not modify anything. Report confirmed issues, plausible risks, limitations and authorized next steps.
