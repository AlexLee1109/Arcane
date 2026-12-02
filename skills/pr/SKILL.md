---
name: pr
description: Prepare and execute authorized pull-request operations with exact artifact identity and integration grants.
---

# Pr

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Confirm repo, operator authorization, branch/target and allowed operations. A request for local work is not a request to push. An authorized owner prepares a focused diff and opens or updates a PR according to repo conventions; do not create duplicates. Use actual host tools; no hardcoded provider or fake URLs. Record real PR identity, head/base, scope and status. Preserve user edits and normal review policy.

PR body: goal/why; concise changes and scope; material tradeoffs and blast radius; verification with actual commands/results; open risks. Follow template and protect sensitive output. Do not claim checks ran if not. Use `technical-writing`.

For authorized multi-child integration, owner PRs target an approved integration ref, not final target. A lead grant binds repository, PR, exact head, exact destination/base, merge method, scope and required checks. Delivery child re-fetches and checks identity/permission immediately before action; if host cannot safely enforce identity or a race is detected, do not merge. Any change invalidates grant, requires affected revalidation and fresh current CI. No bypass, self-approval substitution, or automatic final-target merge. Final PR remains for normal authorized reviewers. If only PR preparation requested, stop there.
