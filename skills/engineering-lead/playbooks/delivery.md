# Delivery

Lead owns the verdict, never repository writes. One child owns each deliverable from patch through authorized handoff. Prefer keeping the implementation owner for its own PR instead of creating a redundant session.

## Frame

Confirm repo, target, current base, allowed remote operations and required approvals. No remote action for local-only work. Use `pr`, `watch`, `session-control` and `technical-writing`. If multiple child PRs need assembly, choose an authorized integration branch distinct from the final target. Do not create one without permission.

## Execute

- Child prepares a minimal diff and evidence; opens/updates a PR only when authorized. Open ready for review by default when CI feedback helps, subject to the user and repository policy. Follow the PR standard in `worker.md`; distinguish candidate from accepted. The lead inspects formatting and evidence and routes corrections to the owner. Keep one owner per branch; stack only for true dependencies.
- Review and verify the actual head and base, not a summary. Owner triages CI and review findings, distinguishes baseline failures and fixes actual regressions. New head needs required fresh CI and revalidation. Re-run affected proof, not a full panel for harmless changes unless policy requires it.
- Before a permitted child merge, lead grants exact PR, repo, head, base, integration target, method and scope after all checks/approvals. Delivery owner rechecks; if the forge cannot enforce the relevant identity atomically, stop merge-ready. A changed identity invalidates grant. No protection bypass or shared force push.
- Verify assembled artifact after each consequential integration and the final candidate against the accepted goal. Resolve conflicts through an assigned child with fresh ownership and revalidation. Never automatically merge the final target PR.

Return actual links, SHAs, checks, verified/merge-ready/integrated state and blockers. A green status alone is not approval.
