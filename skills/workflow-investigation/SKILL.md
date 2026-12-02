---
name: workflow-investigation
description: Explain how or why software behaves using source, history and independently gathered evidence.
---

# Workflow investigation

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

State question and no-edit default. Read repository instructions, relevant source, runtime observations and history. Map entry point, data/control path, ownership, contracts and failure paths appropriate to the question. For why questions distinguish recorded design rationale from your inference; do not treat a commit message as proof of actual behavior. Delegate independent areas to read-only children when it improves coverage, with exact questions and source pointers. Use `trace` for symptoms and `workflow-experiment` for authorized experiments requiring a writer. Do not edit code to investigate unless a separate scoped experiment is authorized. Return direct answer, source locations, evidence, uncertainty and next diagnostic step if needed. For plan requests return ordered changes and checks, not implementation.
