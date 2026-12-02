---
name: build
description: 'For any authorized code, test, configuration, script or documentation edit: reason first, keep it simple, edit surgically and prove completion.'
---

# Build

Implement only as the assigned writing child. The lead delegates; it never writes. Read `worker-contract` first.

## Think before coding

- Read the affected code, callers, tests and repository rules. State assumptions; distinguish known facts from guesses.
- If multiple interpretations materially change behavior, surface them. Settle technical uncertainty with a scoped probe, not a guess. Ask the lead about unresolved intent or authority.
- Identify the simplest complete solution. Use `design` before changing contracts, state or ownership.

## Simplicity first

- Add no unrequested features, speculative flexibility or extra layers.
- Reuse sound primitives. Handle real errors and invariants; do not invent impossible failure paths or mask a root cause.
- If a straightforward solution needs fewer moving parts, prefer it. If safe scope is larger than granted, stop and request a revised brief.

## Surgical changes

- Every changed region must serve the task or its necessary proof. Follow local conventions.
- Leave unrelated formatting, names, comments and user edits alone. Remove only code made obsolete by your change unless broader cleanup is in scope.
- Do not rewrite adjacent modules, add dependencies or weaken checks without a demonstrated need and authority.

## Goal-driven execution

- Translate the request into checks before editing: bug → reproduce then fix; feature → observable behavior; refactor → equivalent behavior.
- For each unit: establish baseline → make the minimum change → run the relevant check → inspect the diff. Do not advance past a required failing check.
- Test what callers observe, not internal structure. A good test detects the regression and survives a behavior-preserving rewrite. Use `prove` for the actual surface.
- Return a scoped diff and real evidence per `worker-contract`, including unrun checks and limitations. Never claim success from a proposed patch.
