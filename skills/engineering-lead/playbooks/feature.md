# Feature

The lead owns design, assignment and acceptance. Children own changes.

1. Trace existing callers, data shape and constraints. Use `design` for a boundary or state change; identify minimum scope, behavior to preserve and acceptance examples.
2. Name prerequisites, independent lanes, shared mutable state and the minimum useful number of writers. Prefer one writer; use `playbook-swarm` only for disjoint independent lanes.
3. Resolve material technical uncertainty with `playbook-experiment`, not endless discussion. Choose one viable design before assigning production writes.
4. Dispatch scoped implementation children under `worker-contract` with `build`, exact ownership and behavior checks. Sequence verified units; keep the change surgical.
5. Prove the intended and relevant negative behavior on the real surface. Use independent verification/review for consequential changes. Correct via the writer, not the lead.
6. Deliver the verified local artifact or route explicitly authorized PR work to `playbook-delivery`. Report outcome, evidence and gaps.
