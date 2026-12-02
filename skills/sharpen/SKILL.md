---
name: sharpen
description: Improve a request into precise, testable engineering intent without expanding scope or executing it.
---

# Sharpen

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Restate the problem, current constraints and smallest useful outcome. Identify what facts a competent engineer needs, which authoritative source would settle them, and what check proves success independently of the agent's assertion. Distinguish reversible technical choices from product/permission decisions. Rewrite the request as a brief with goal, scope/non-goals, inputs, acceptance and constraints. Prefer the fewest requirements that fully define success. Do not add new features, blanket process or permission. If asked only to improve a prompt, return the prompt and no execution.
