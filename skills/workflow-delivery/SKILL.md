---
name: workflow-delivery
description: Coordinate authorized branch, PR, CI and integration actions through dedicated children.
---

# Workflow delivery

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Confirm explicit delivery scope, actual repo and target, permitted remote writes and policy gates. Inspect base/dirty state and existing PRs. No automatic remote operations for local work. Assign a delivery child for any repository changes, commits, pushes, PR creation or conflict fixes; lead never applies patches. Use `pr`, `watch`, `technical-writing` and `session-control`.

For one deliverable: owner prepares verified diff, opens/updates authorized PR and monitors current CI. No final-target merge. For multiple deliverables: establish an authorized integration branch, assign one isolated owner per child PR; dependencies stack only when genuinely required. Verify each child at its actual head/base, including independent proof where applicable; integrate only if allowed and all required checks, approvals and precise current identity are satisfied. Grant exact PR, head, base, target, scope and merge method; child rechecks immediately. If exact safe merge cannot be enforced, stop merge-ready. Any change revokes grant. Revalidate affected behavior after integration, and final assembled target separately. No direct final target writes, protection bypass or force-push shared refs.

Report actual PR links/identities, checks, merge-ready status, integration state and limitations. A green check is not permission. A PR description records intent, scope and proof.
