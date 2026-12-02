---
name: verification-harness
description: Design or build a reusable isolated driver for real application behavior.
---

# Verification harness

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Inspect repo startup, user-facing surfaces, existing test drivers, seed fixtures, auth requirements and isolation constraints. Prefer the existing supported harness; identify the smallest missing proof. Define start, readiness, interaction, expected observation, evidence capture, teardown and reset. Use ephemeral nonproduction resources, test identities, independent ports/data dirs and redacted artifacts. Do not use real secrets or shared state without explicit safe authority.

A new harness is an implementation task: only an authorized child writes it. Reuse repo tools; avoid an extra framework unless necessary. Prove the harness detects a known negative or baseline and observes the intended positive behavior. Fail loudly for wrong target or missing readiness; do not silently skip. Document reproducible commands, prerequisites and coverage. If startup or interaction is inaccessible, say what is blocked. The lead never writes a helper script itself.
