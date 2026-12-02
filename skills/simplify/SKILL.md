---
name: simplify
description: Reduce complexity and prevent recurrent mistakes without unrelated cleanup.
---

# Simplify

**Role boundary:** When routed by the engineering lead, these instructions never authorize the lead to implement or perform repository writes. Assign those actions to a real, scoped child under `worker-contract`; stop affected writes if delegation is unavailable.

Identify actual complexity: duplicated authority, unnecessary state, wrappers, flags, dead paths introduced by the change, and difficult-to-follow transitions. Prefer deletion, a direct data representation or one source of truth before adding mechanisms. Demonstrate that behavior and supported contracts survive. Do not delete established behavior or unrelated legacy code just to shrink the diff. Establish the expected reader or maintenance improvement, not line count alone.

For recurring mistakes, choose the strongest economical enforcement: remove the invalid path architecturally, constrain types/interfaces, add targeted static checks, then behavioral tests; document remaining judgment last. Prove the enforcement rejects a real representative mistake and permits legitimate behavior. Scope repository-wide cleanup separately. The lead proposes; an authorized child changes files.
