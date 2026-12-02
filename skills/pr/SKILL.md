---
name: pr
description: Prepare and execute authorized pull-request operations with exact artifact identity and integration grants.
---

# Pull requests

Follow `engineering-lead` and `worker-contract` role and authority boundaries. The lead delegates all writes.

- Confirm repo, operator authorization, branch/target and allowed operations. A request for local work is not a request to push.
- An authorized owner prepares a focused diff and opens or updates a PR using the PR standard in `worker.md`; do not create duplicates. Use actual host tools; no hardcoded provider or fake URLs.
- Record real PR identity, head/base, scope and status. Preserve user edits and normal review policy.

- Follow the authoritative Pull requests section of `worker.md`: ready for review by default, conventional scoped title, ordered headings, at most 40 lines, and links to detailed evidence. Required templates and explicit authorized exceptions take precedence. Use `technical-writing` to make each section concise. Report unresolved risks and actual verification, not intended checks as completed.

- For authorized multi-child integration, owner PRs target an approved integration ref, not final target. A lead grant binds repository, PR, exact head, exact destination/base, merge method, scope and required checks.
- Delivery child re-fetches and checks identity/permission immediately before action; if host cannot safely enforce identity or a race is detected, do not merge. Any change invalidates grant, requires affected revalidation and fresh current CI.
- No bypass, self-approval substitution, or automatic final-target merge. Final PR remains for normal authorized reviewers.
- If only PR preparation requested, stop there.
