# Architecture and operating boundaries

The lead owns intent and acceptance, not implementation. A native child owns a bounded deliverable. Separate reviewers and verifiers evaluate consequential changes without taking over the implementation. An authorized delivery child performs any repo write needed for integration.

| Responsibility | Lead | Writing child | Verification child | Delivery child |
|---|---|---|---|---|
| Define intent, minimum scope and gates | Owns | Acknowledges | Reads | Reads |
| Write product code, tests, scripts, docs | Never | Scoped | No product edits | Integration only if granted |
| Read code and evidence | Yes | Yes | Yes | Yes |
| Generate isolated repro/prototype | Never | If granted | If separately granted | No |
| Accept result and authorize integration | Owns | No | Evidence only | No |
| Execute authorized commit, PR or integration | Never | If granted | No | If granted |

## Task lifecycle

Each child assignment carries a stable task ID, intent revision, accepted scope, source snapshot, write ownership, acceptance checks, restrictions and an expected artifact. The host must return an actual session receipt. The lead tracks observed status and reconciles state before retries, cancellation, ownership transfers or delivery. A child returns concrete evidence tied to the artifact. No simulated agent counts as delegation.

## Execution modes

Read-only work produces an answer, plan or findings. Local implementation produces a tested workspace result or safely applied child artifact without remote writes. Authorized delivery permits only named remote actions. Changes to a PR head or base revoke its integration grant. Final target merges remain subject to normal human/organization review; automated final merges are prohibited by this framework.

## Adaptive depth

A simple edit needs one writer and proportional checks. A boundary change adds design and independent verification. A consequential uncertainty uses `workflow-experiment`: one focused probe by default, or comparative experiments when the choice warrants the cost. `workflow-swarm` coordinates complementary independent lanes, not competing solutions by default. A missing essential capability blocks affected implementation. The framework does not assume a particular session API, model or repository service.
