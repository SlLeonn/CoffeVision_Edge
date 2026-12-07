# CoffeeVision Edge — repository instructions

Read [the project specification](docs/spec.md) before changing the experiment and [the team plan](docs/project-plan.md) before picking work. Use the [README](README.md) for setup and command examples.

- Keep the implementation small. The target is local object detection on a single photo: original-image `xyxy` pixel coordinates, class ID/name and confidence. An empty detection list is a valid result. Keep the CLI and local demo on the same prediction path.
- Use the official CoffeeLeaf-CO v2.1.0 grouped split. Tune on validation, not test. Freeze the checkpoint, image size and thresholds before the final test and live demo. Preserve the audit caveats when reporting results.
- For the Pi comparison, export the same checkpoint and follow the [benchmark protocol](docs/spec.md#benchmark-protocol). Never present a documented capability or synthetic check as a result measured on hardware.
- Keep datasets, photos, checkpoints and generated runs out of Git. Commit configuration, code and reproducible instructions. Do not publish a Hugging Face Space; the agreed project scope uses a local interactive demo.
- For behavior changes, add or update a focused check and run `python3 -m unittest discover -s tests -v`. If commands change, check their help and update the README. Report checks that need missing data, weights or hardware instead of marking them passed.
