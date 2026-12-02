---
name: decision-log
description: Maintain compact durable task decisions and evidence for extended or multi-session work.
---

# Decision log

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Use approved task storage or session metadata; do not write tracking files in product repos unless explicitly authorized and assigned to a child. Keep one canonical log, not separate contradictory histories.

| Field | Record |
|---|---|
| timestamp/task/revision | Actual time and stable task identity |
| decision | Chosen outcome or action |
| alternatives | Material rejected alternatives, briefly |
| rationale | Why it meets the goal with less risk or scope |
| evidence | SHA, result receipt, file/line, approved artifact pointer |
| result | Observed status or open question |

Log scope changes, ownership transfer, verification results, budget stops and integration grants. Keep private data out; link rather than copy large logs. Before resuming, reconcile live state with the log. A log entry is not authority or proof on its own. Keep summaries short and useful to a replacement owner.
