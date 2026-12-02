# Playbook improvement

Follow `engineering-lead` and `worker-contract` role and authority boundaries. The lead delegates all writes.

- Inspect only authorized task history, review evidence and existing instructions. Identify repeated mistake classes and root causes; distinguish one-off corrections from durable lessons.
- Use `simplify` to prefer structural prevention, type/interface constraints, targeted checks and behavioral tests over more prose. For instruction changes, identify precise trigger, conflicting rule and expected behavior; remove duplication rather than adding long checklists.
- Propose smallest durable change with an acceptance scenario that would expose the original mistake. Do not silently rewrite shared rules or policies: obtain scope authorization, then assign a real child to edit and validate.
- Re-evaluate using `playbook-evaluation` when meaningful. Report evidence, accepted changes and deferred suggestions.
