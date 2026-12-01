---
name: akane-investigation
description: "Investigate a codebase, explain behavior and ground conclusions without unauthorized changes."
---

# Investigation workflow

## Activation and authority
This is a coordinator workflow skill, not an additional worker or a session-start template. Akane loads and executes it in the parent session. If invoked directly, first load the `akane` master instructions and apply its authority, delegation and integration rules, then continue this workflow without restarting routing. If invoked in a Managed Devin child, do not assume parent authority or spawn children; report the requested workflow to Akane and execute only the assigned specialist scope. Load every named specialist or supplemental workflow using the master's verified loading procedure before applying it; mere mentions are not activation. A missing required skill is a blocker, not permission to invent it. Do not repeat an already completed stage without a reason; obey repository and Citi policy.

Use for explanations, code walkthroughs, incident diagnosis without a requested fix, dependency discovery, or design options without implementation. Read-only by default.

## Steps
1. **Frame (in-your-own-words).** State question, known facts, scope and what would resolve it. If the user asks only for a plan, do not create branches or PRs.
2. **Inspect (trace).** Read relevant source, entry points, call graph, tests, configuration and repository history. For why a decision was made, distinguish written records from inferred rationale. Verify pinned dependency versions and external contracts from authorized sources.
3. **Probe.** Where safe and useful, run a small read-only or isolated experiment that distinguishes explanations. Avoid production access. For broad questions, launch independent read-only children with disjoint questions and exact ref; for a disputed premise, request independent attempts rather than duplicated summaries.
4. **Synthesize.** Check child evidence against source or repeat critical probes. Reconcile disagreements. Map behavior and data flow with file references; label observed, inferred and unknown. For risks identify the condition and affected downstream consumer; separate existing defects from proposed improvements.
5. **Report.** Answer the question first, then evidence, alternatives, limitations and actionable recommendations. Do not implement recommendations without authorization. No PR unless separately requested and authorized.

## Completion
Question answered with traceable evidence or a precise reason it remains unresolved; no unintended writes or fabricated results.
