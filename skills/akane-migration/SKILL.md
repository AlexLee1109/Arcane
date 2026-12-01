---
name: akane-migration
description: "Coordinate compatibility-aware upgrades, migrations and phased modernization."
---

# Migration and modernization workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use for library/runtime upgrades, API/schema changes, service moves, data transformations and large phased code changes. Production migrations and deployments are outside this workflow's grant.

## Steps
1. **Inventory (trace + design).** Establish source/target versions and contracts; enumerate callers, data producers/consumers, schema, build/dependency and deployment dependencies. Identify version coexistence, rollback constraints and data sensitivity. Inspect existing upgrade guidance and actual pinned versions.
2. **Plan phases.** Define ordering and independently verifiable checkpoints, compatibility window, migration idempotency, backfill/replay semantics, error recovery, rollback or roll-forward conditions, and tests. Identify required approvals. Use authorized sandbox/synthetic data; no real data modification. For externally visible contracts, retain compatibility as required rather than deleting legacy paths prematurely.
3. **Baseline (prove).** Capture behavior and representative data invariants before change; include old/new version compatibility where relevant. Record counts/checksums or equivalent validation for synthetic datasets, and failure recovery cases.
4. **Build waves.** Create integration branch; assign a single owner per coupled migration slice with explicit prerequisites and file ownership. Parallelize independent modules only. For broad repetitive edits, use a deterministic script/codemod if useful, review its scope and prove the result. Validate each wave before dependents start; avoid half-migrated consumers. Commit verifiable units and open child PRs.
5. **Verify (prove + review + guard as needed).** Exercise schema/contract compatibility, re-runs, interruption/recovery, data integrity and rollback/roll-forward in sandbox. Compare behavior against baseline; confirm build/test matrix and pinned dependencies. Check callers outside the immediate diff.
6. **Integrate.** Use `akane-delivery` for each authorized wave, serializing dependent merges. Reconcile exact integrated SHA at each phase. Do not perform irreversible operations or remove legacy contracts outside authorized phase.
7. **Report.** Document ordered changes, compatibility/rollback notes, verification, remaining rollout/manual approvals and final PR. Distinguish code ready from deployed.

## Completion
Authorized code migration complete for planned phase, invariants and compatibility evidenced, recovery documented and no production execution implied.
