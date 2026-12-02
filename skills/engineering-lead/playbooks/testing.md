# Playbook testing

Follow `engineering-lead` and `worker-contract` role and authority boundaries. The lead delegates all writes.

- Identify consumer-visible contracts, likely defect classes and current coverage quality; do not optimize line coverage alone. Choose the smallest missing checks, relevant positive/negative cases and realistic fixtures.
- Assign a child to implement tests in owned paths using existing harnesses; production changes require their own granted scope. Prefer failure-before-fix evidence or controlled negative checks; avoid brittle assertions about internals.
- If real-surface verification is absent, use `verification-harness`. Verify test isolation, determinism and actual assertions; run relevant baseline and final suites.
- Do not weaken tests or hide failures to obtain green. Report what regressions are caught, commands/results and gaps.
