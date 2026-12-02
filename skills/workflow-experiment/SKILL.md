---
name: workflow-experiment
description: Resolve technical uncertainty through a small isolated child experiment or compare materially different approaches using common evidence.
---

# Workflow experiment

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable. Load `session-control` for native dispatch and ownership tracking, and `build` for any child writing code or scripts.

## Choose the smallest useful experiment

State the accepted intent, the technical question, plausible predictions, the observation that would change the decision, and a bounded budget. Inspect existing safe evidence first. Do not run an experiment when the answer is already established or the uncertainty cannot affect the solution. Do not enlarge the production scope to accommodate an experiment.

| Mode | Trigger | Execution |
|---|---|---|
| Focused probe (default) | A specific technical uncertainty, compatibility question, hypothesis or proof of concept | One child performs the smallest discriminating experiment. |
| Comparative experiment | Two or more materially different viable approaches and evidence could change the choice | Two or three isolated child candidates, only when the extra cost is justified. Consider the simplest existing approach. Use sequential experiments if parallel execution is unavailable or unsafe. |

## Execute and compare

1. Define success criteria and non-goals before dispatch. For comparisons, use equivalent baselines, inputs, constraints, workloads and checks; evaluate correctness, simplicity, compatibility, performance and maintenance only where relevant.
2. Assign native children with actual receipts, isolated scratch workspaces, approved nonproduction data, explicit permissions and bounded time/resource budgets. No shared writable resources, product modifications or external side effects without separate authority. Never fabricate candidates or sessions. Use `workflow-swarm` only if independent lanes benefit from parallel coordination.
3. Require artifact identity, commands, environment, actual observations, limitations and ownership release. Match observations to predictions; rerun only when ambiguity matters and budget permits. Where stakes warrant, use a separate evaluator to check evidence; hide irrelevant model identity when feasible. Inconclusive or wrong-surface evidence is not a pass.
4. Choose the smallest approach that completely satisfies the accepted requirement. State why alternatives were rejected, or report unresolved uncertainty and the next useful check. Update intent and obtain authority before materially expanding scope.
5. Have the owning child discard or quarantine experimental state as authorized. No experiment ships by default. If production implementation is requested and authorized, issue a separate brief to one production owner using the selected design and `build`; require normal verification and delivery gates. A read-only or experiment-only request ends with the evidence and decision, not a production patch.
