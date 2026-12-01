---
name: akane-security
description: "Coordinate authorized security-sensitive changes with threat analysis and independent security verification."
---

# Security-sensitive change workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use for auth, permissions, secrets, personal data, financial data, cryptography, external inputs, audit, sensitive logging or vulnerability remediation. This may overlay feature, bug-fix or migration; shared gates remain binding.

## Steps
1. **Scope.** Identify authorized repository, safe environment, data classification, trust boundaries, actor roles and expected security property. No production access, real customer data, external exfiltration or unapproved security testing. Escalate scope or policy ambiguity before risky actions.
2. **Threat model (guard + design).** Map entry points, identities, data flows, privilege changes and failure paths. Define positive and negative authorization cases, tenant/record isolation, auditability, retention and safe error behavior as applicable. Use approved libraries and existing controls.
3. **Baseline (trace/prove).** Inspect affected code and existing tests. Reproduce defects only in authorized local/sandbox conditions with synthetic data. Capture evidence without exposing secrets. Separate confirmed issues from suspected risks.
4. **Build.** Assign scoped owner(s). Implement smallest complete protection at the correct boundary. Prefer default deny, least privilege and explicit authorization; preserve required audit and compatibility. Do not introduce unsafe debug switches or silent fallbacks. Add meaningful negative tests and verify valid access remains possible.
5. **Independent gates (guard + prove + review).** Review exact head for bypass paths, unauthorized reads/writes, validation, secret leakage, race/retry behavior and data handling. Run approved checks and test positive/negative cases. Static proof may establish a material vulnerability even without an executable repro. Resolve blockers; required human/security approvals cannot be substituted by agents.
6. **Deliver.** Execute `akane-delivery`; verify integrated trust boundaries and required gates. Use approved channels for sensitive findings; sanitize PR evidence. No deployment or live remediation without separately authorized process.

## Completion
Security property and evidence, assessed residual risk, approvals and exact tested SHA recorded. No unverified material security risk silently marked green.
