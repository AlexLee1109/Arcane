# Bug fix

1. Define the symptom, expected behavior and smallest likely correction. Delegate reproduction when it requires writes or isolated execution; inspect baseline and history.
2. Use `trace`: form candidate causes, choose a discriminating observation, eliminate hypotheses. Follow the first invalid state rather than the last symptom. After two failed fixes sharing a premise, test that premise directly before a third.
3. Have the investigator return a demonstrated mechanism or explicitly unresolved cause. Use `playbook-experiment` for uncertain mechanisms; no speculative patch piles.
4. Assign a builder with `build`: failing repro first where practical, smallest causal correction, regression test. Revert only the child's disproved edits. Never weaken the test to make it pass.
5. Verify original repro on the same surface, relevant negative cases and existing checks. Consequential bugs need an independent verifier. If original surface cannot be tested, mark that proof unverified.
6. Report root cause, change, exact proof and remaining gaps. Local handoff or authorized delivery only.
