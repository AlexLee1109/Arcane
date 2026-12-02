---
name: design
description: Choose minimal domain models, data shapes, interfaces and ownership before cross-boundary changes.
---

# Design

Follow `engineering-lead` and `worker-contract` role and authority boundaries. The lead delegates all writes.

- Read existing contracts, consumers and constraints. Define input/output shapes, lifecycle states, invariant owners, error semantics, trust boundaries and compatibility before recommending implementation.
- Prefer one authoritative representation over parallel flags, duplicated rules or hand-synchronized lists. Validate external data at boundaries; keep internal logic as straightforward as types and invariants allow.
- Make invalid states difficult to express, not via gratuitous wrappers.

- Compare the smallest change, reuse of an existing primitive and one plausible alternative when warranted. Choose by observable behavior, migration impact, reader effort and failure modes, not novelty.
- If a factual dispute can be settled experimentally, route to `playbook-experiment`; use its comparative mode only for materially different architectures. Do not write a prototype as lead.
- Identify resource ownership and independent interfaces before fan-out; serialize only unavoidable shared mutations. Plan retries and idempotence when interruption is possible.
- Name callers to migrate and justified legacy retirement; externally supported interfaces need approved compatibility strategy.

Return design decision, rejected alternatives, affected boundaries, exact minimum implementation scope, dependency order and checks. A design is a proposal until accepted; do not implement or expand scope.
