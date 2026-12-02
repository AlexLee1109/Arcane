# Playbook migration

Follow `engineering-lead` and `worker-contract` role and authority boundaries. The lead delegates all writes.

- Inventory actual consumers, compatibility commitments, data and rollback/recovery requirements. Establish target contract and smallest safe transition; distinguish internal callers from externally supported interfaces.
- Use `design` and `guard` for boundaries. Do not execute production migrations or irreversible data operations under a code-change grant.
- Plan independently verifiable units with prerequisites and exit checks; assign isolated children where possible, serialize shared schemas/lockfiles/contract changes. Migrate internal callers and retire obsolete paths when safe; keep transitional compatibility only if needed.
- Verify old/new cases, recovery and data invariants on approved fixtures. Require separate review for material changes.
- Report current migration state, remaining transition steps and explicit execution limits.
