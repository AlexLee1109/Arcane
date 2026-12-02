---
name: workflow-recovery
description: Pause, resume or recover actual session state without duplicate writes or stale authority.
---

# Workflow recovery

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

For stop/cancel, immediately revoke affected grants, request native stop, and verify or quarantine unconfirmed workers before other steps. For resume, reconcile intent revision, ledger, session receipts, current refs, artifacts, dirty state and permission. A prior completion message is not sufficient. Identify last verified unit, active owners, stale results and outstanding gates. Do not restart everything or duplicate a potentially active session. Resume safe work, transfer ownership only after prior writer is quiescent, and send revised brief from verified snapshot. Bound retries and preserve user changes. Recheck grants and checks after any head change. Report recovered state, remaining tasks and blockers; no fabricated session state.
