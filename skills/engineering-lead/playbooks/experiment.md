# Experiment

Resolve the question, not a bigger task. All experimental edits belong to native children in isolated scratch scopes.

- State the decision, competing predictions, observation that distinguishes them and budget. Inspect existing evidence first; skip an experiment that cannot change the choice.
- Default to one focused probe. For a material architectural choice, use two or three isolated candidates with common baseline, workload and checks; sequential execution is fine. Do not make every feature a bakeoff.
- Assign real children with `worker-contract` and `build`, safe fixtures, isolation and explicit artifact handoff. No production writes, unapproved data or shared state. Use `playbook-swarm` only for independent lanes.
- Compare actual results by correctness, simplicity, compatibility, cost and maintainability as relevant. Require environment, command, observed output and artifact identity. An inconclusive experiment remains inconclusive; an independent judge checks consequential comparisons when useful.
- Choose the smallest complete approach and explain why. Have the owner discard/quarantine scratch state as authorized. Do not ship a prototype automatically: assign one production owner under normal build and proof rules only when implementation is requested.
