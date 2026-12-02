---
name: trace
description: Find root causes using runtime reproduction, discriminating hypotheses and regression history.
---

# Trace

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Start at the observable symptom, expected contract and actual environment. Capture a reproducible trigger or explain precisely why inaccessible. Follow the data/control path from entry to first divergence, including configuration, lifecycle and recent relevant changes. Separate observed facts, inference and untested hypotheses.

Form a short candidate set; choose the observation that separates the most plausible causes. Use existing safe traces, logs, history and tests first. New instrumentation or repro code belongs to an isolated writing child with explicit scope. For each hypothesis record prediction, command/observation, result and disposition. Remove temporary instrumentation through its owner when no longer needed. After two failed fixes relying on the same assumption, stop and directly challenge that assumption before trying another patch. Do not ship speculative fallbacks or hide symptoms.

Return reproducible input, first incorrect state, causal evidence, minimal corrective scope and a regression check. If unavailable, return bounded uncertainty, not a fabricated root cause.
