# Swarm

Parallelize to improve throughput or coverage, not to maximize session count.

1. Name common goal, snapshot, lane question, prerequisite and evidence for each lane. Separate state before serializing; if a shared invariant cannot be split, use one writer.
2. Dispatch the minimum useful number of real children through `session-control`. Independent read-only lanes may run together; writes require disjoint paths/resources and isolated workspaces. Keep one owner per artifact. Respect budget and concurrency.
3. Track live receipts; collect partial results as they arrive. Do not spawn duplicates for a slow child. Resolve disagreement with decisive evidence; deduplicate findings by cause.
4. For implementation, integrate only through an authorized child after writers release ownership. Verify assembled behavior, not merely each lane. For review, report missing coverage and unresolved findings; no edits by reviewers.
