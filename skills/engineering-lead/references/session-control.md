# Session control

## Discover and dispatch

Prefer the host's built-in managed child sessions for isolated work. Inspect the actual tool schema and use its create, status, message and stop operations where available. Never invent calls, use a personal API key or pretend an in-thread persona is a child. Use only authorized repo/environment and budget. If the host offers structured output, request the worker receipt fields; do not depend on it to load skills.

Send the complete child kickoff from `engineering-lead`. Record the creation receipt immediately and confirm actual repo/base, instruction access and ownership before writes. Separate VM/local workspaces need a real authorized transfer channel; verify it before dispatch. Never assume parent files are visible to a child.

## Track and steer

Maintain one ledger: task ID, native session ID/link, intent revision, role, base, workspace, owner, permitted effects, dependencies, budget, latest observed state, artifact, gates and grants. States: planned → dispatched → active → candidate → accepted → delivered; blocked, failed and cancelled are explicit alternatives. Only observed receipts advance state. Use real native messages to clarify or correct an active owner. Reuse that owner for bounded corrections rather than spawning duplicate writers.

Wait via actual completion events or supported bounded polling; do not spin or promise unsupported monitoring. Use host limits; when no limit is specified allow one correction and one replacement for a recurring cause, then report blocker. If creation times out, reconcile by receipt/task metadata before retrying. No duplicate writer while original state is unknown.

## Stop and resume

Revoke permissions/grants, request native cancellation, verify quiescence or quarantine the workspace/ref and reject late output. Resume from observed ledger, actual session status and verified artifact; never from a status summary alone. Transfer ownership only when the prior writer is quiescent and checkpoint accounted for. If cancellation or recovery cannot be confirmed, report the uncertainty and block affected writes/integration.
