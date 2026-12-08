# CoffeeVision Edge — repository instructions

Use **Spec-Driven Development (SDD)** as the repository workflow. Read [the SDD workflow](docs/sdd.md), [the project specification](docs/spec.md), and [the team plan](docs/project-plan.md) before changing behavior. Use the [README](README.md) for setup and command examples.

- Read the team plan before picking work and the project specification before changing the experiment.
- For a new or changed behavior, document the requirement, acceptance checks and a short plan before implementation; update the specification when requirements change. Preserve existing constraints and ask when a consequential decision is unresolved. Small fixes can use a short addition to the existing specification; do not create unnecessary frameworks or duplicate sources of truth.
- Delegate an independent bounded review or investigation to `project-reviewer` when supported and useful; include the relevant specification, exact task and expected evidence. Wait for its result before relying on it. The parent owns integration, verification and user-facing conclusions. Do not delegate overlapping writes in a shared worktree.
- Use the session's model and provider; never assume a subagent can switch providers or has access to another teammate's credentials. Follow the runtime's higher-priority safety and approval rules. Never store secrets in repository configuration.

- Keep the implementation small. The target is local object detection on a single photo: original-image `xyxy` pixel coordinates, class ID/name and confidence. An empty detection list is a valid result. Keep the CLI and local demo on the same prediction path.
- Use the official CoffeeLeaf-CO v2.1.0 grouped split. Tune on validation, not test. Freeze the checkpoint, image size and thresholds before the final test and live demo. Preserve the audit caveats when reporting results.
- For the Pi comparison, export the same checkpoint and follow the [benchmark protocol](docs/spec.md#benchmark-protocol). Never present a documented capability or synthetic check as a result measured on hardware.
- Keep datasets, photos, new checkpoints and generated runs out of Git by default. The explicitly shared baseline weights and evaluation plots are exceptions documented in the README; do not publish additional artifacts without authorization. Do not publish a Hugging Face Space; the agreed project scope uses a local interactive demo.
- For behavior changes, add or update a focused check and run `python3 -m unittest discover -s tests -v`. If commands change, check their help and update the README. Report checks that need missing data, weights or hardware instead of marking them passed.
