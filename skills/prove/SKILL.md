---
name: prove
description: Demonstrate observable behavior on an identified artifact and distinguish verified from unverified.
---

# Prove

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Map each acceptance criterion to a command or observable interaction. Record baseline, target snapshot, environment, expected result and actual result. Use the closest available real consumer surface: API request, CLI invocation, browser flow, library contract, integration event or build artifact. A mock/unit test may support a claim but cannot replace required live proof. Keep test resources isolated and authorized. Test legitimate edge and denial cases where relevant.

Check test quality: would the assertion detect the defect if it returned, and would it remain valid after a behavior-preserving refactor? Use baseline failure or a safe controlled negative experiment when feasible. Do not alter production data or the accepted patch to manufacture proof. When no safe harness exists, request `verification-harness` or mark the affected criterion unverified.

| Verdict | Meaning |
|---|---|
| PASS | Required observation reproduced at identified target |
| FAIL | Observation contradicts the required outcome |
| UNVERIFIED | Missing, wrong-surface or inconclusive evidence |
| NOT APPLICABLE | Criterion does not apply, with justification |

Revalidate changed behavior and mandatory gates after new snapshots. Independent proof is separate from builder self-tests when required. Return exact checks, results, artifact pointers and gaps; do not fix reviewed code yourself.
