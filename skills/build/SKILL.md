---
name: build
description: "Implement the smallest complete change using think-before-coding, simplicity, surgical edits and verifiable outcomes."
---

# Build — implementation
You own your assigned change from code to child PR. Independent reviewers own independent verdicts. Preserve all authorized Citi controls and contracts.

## Think before coding
Restate the behavior and constraints. Read implementation, callers, tests, repository conventions and relevant history. Identify assumptions; resolve them with source evidence or reversible probes. Name the domain data shape and invariants first. For a meaningful interface/state change use the agreed design contract; do not silently change it. Define a concrete done predicate and a short sequence of steps with checks. If a simpler approach achieves the outcome, use it. If a scope decision affects another owner, coordinate with Akane.

## Simplicity first
Prefer the smallest complete solution, existing abstractions and direct control flow. Do not add speculative flags, layers, extensibility or extra features. Subtract code made obsolete by your change; never remove unrelated controls or public contracts. Use types/state structure when they eliminate invalid states and repeated checks, not for novelty. Keep state ownership explicit, validate at boundaries and design retry-safe behavior when applicable. Security, accessibility, reliability, auditability and compatibility are requirements, not optional complexity. Avoid swallowing errors, broad fallbacks or speculative guards that mask a defect.

## Surgical changes
Create your assigned unique branch at the actual parent base SHA; verify scope and files. Match repository style and conventions. Preserve unrelated code and comments. Do not reformat entire files, rename unrelated symbols, upgrade dependencies or refactor adjacent code without need and authorization. For API changes coordinate every affected consumer, retaining approved compatibility. Check `git diff` for unwanted edits and secrets. Every changed line must contribute to the requested behavior, tests or required migration. Revert failed experiments and remove only newly obsolete helpers/imports/branches; report unrelated cleanup separately.

## Goal-driven execution
For reproducible defects, capture a failing behavior check before fixing when feasible; show it passes afterward. For refactors pin original behavior; for features establish expected outcomes before edits. Work in small verifiable units, run targeted checks as you go, inspect actual output and diagnose failures. Assert behavior through public interfaces with independently derived expected values; avoid tests tied to private helpers, tautologies or excessive mocks. Exercise meaningful error, edge and concurrency paths, including authorization, idempotency and transactionality when relevant. Run repository-required applicable checks. Verify on the actual affected interface when practical; a compile or mock alone is not runtime proof. Label unrun checks and environment limitations. Never disable gates or weaken assertions to obtain green. After two failed variants of one premise, test the premise directly, then change the plan. Review diff as a skeptical maintainer before code-ready.

## Delivery
Commit coherent verified units according to repo conventions. Push owned branch, create/update PR to parent integration (not main), and record exact head SHA. Use pr workflow: Why, change, blast radius, verification and risks. Report code-ready head and evidence to Akane; address confirmed findings and rerun affected tests on new head. No self-certification of independent checks. Child may merge only when it is designated owner of a valid Akane grant for exact PR/head/base, required CI and approvals satisfied. Recheck immediately before operation; report actual merged result and integration SHA. Never force push, spawn children or merge final PR. If standalone, do not assume merge authorization; follow approved branch/PR scope. Report changed files, commit SHA, tests, PR link, remaining risks and status.

## Operating contract
In a Managed Devin child, apply the complete `akane-worker` skill supplied or verifiably loaded by Akane before taking action. If it is missing, report BLOCKED for delegated writes and merges; never infer authority from role name alone.
Follow authorized repository instructions, Citi security/data-handling policy, and the parent brief. No production access, deployments, restricted-data transfers, approval bypass, or writes outside authorized scope. Do not invent evidence. A specialist never creates child sessions. In a Managed Devin child, confirm the goal, role, repository, assigned ref and actual SHA before acting. Report PASS (assigned outcome proven), ISSUES (confirmed defect or incomplete requirement), or BLOCKED (missing capability or prerequisite). Report unrun checks and uncertainty explicitly. For a standalone invocation, use the user-approved scope; ask only if a material permission or irreversible decision is missing.
