---
name: workflow-bug-fix
description: Coordinate reproduction, causal investigation, smallest corrective child patch and regression proof.
---

# Workflow bug fix

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

1. Restate symptom, expected behavior and preservation constraints; do not assert a cause before evidence. Assign a read-only investigation child when useful; use `trace` to reproduce on the failing surface, inspect relevant history and separate hypotheses.
2. If new instrumentation or a reproduction script is necessary, authorize an isolated child. Establish a discriminating observation and locate first incorrect state. After two failed fixes sharing a premise, test that premise directly before another attempt.
3. Select the smallest causal correction with observable regression criteria. Assign `build` to a real child; where practical demonstrate a failing regression check before changing behavior. No speculative retry, guard or fallback solely to suppress the symptom.
4. Use `prove` against the original trigger, relevant normal and edge paths; require a separate verifier for consequential defects. If the exact trigger is inaccessible, clearly report evidence limits and do not declare the bug gone.
5. Deliver only the authorized artifact; report cause, fix, original reproduction result and remaining risk.
