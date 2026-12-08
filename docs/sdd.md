# Spec-Driven Development

The repository uses SDD: requirements and acceptance evidence guide implementation, not the other way around. This is a lightweight team convention; no external SDD tool or account is required.

## Workflow

1. **Specify.** For a new capability or changed behavior, first update the relevant part of [spec.md](spec.md), or add a narrowly scoped document under `docs/` linked from it. Describe the problem, inputs/outputs, constraints, acceptance criteria and unresolved decisions. Preserve the original requirements. Ask the team when a consequential decision is unclear.
2. **Plan.** Break the approved scope into small tasks, identify owners and dependencies, and state the checks and required equipment. Keep project-wide milestones in [project-plan.md](project-plan.md); add a small task list next to a feature spec only when useful.
3. **Implement.** Use the smallest change satisfying the spec. Add a focused deterministic test before a behavior change when a clear runnable test is possible. Avoid silently widening scope.
4. **Verify and hand off.** Run the relevant checks and report actual outcomes, unrun tests and hardware limitations. Review the change against the spec; update documentation and the task's status only after evidence exists. When requirements change, update the affected spec and checks before changing behavior.

For an already-understood trivial correction, a concise spec amendment and proportional verification are enough. A request to investigate or propose is read-only unless implementation is authorized.

## Sources of truth

| File | Purpose |
|---|---|
| [spec.md](spec.md) | Product contract, research, evaluation and benchmark protocol. |
| [project-plan.md](project-plan.md) | Team phases, ownership and handoffs. |
| [../AGENTS.md](../AGENTS.md) | Shared repository instructions for agents. |
| [../README.md](../README.md) | Setup and runnable commands. |

The existing `odd/tasks/coffeevision-skeleton.md` is **historical evidence**, not an active workflow or a second specification. Preserve it for provenance. This convention does not alter an individual's global agent installation or override higher-priority runtime rules; team members must configure their own tools if they want to disable external workflows.

## Working with assistants

The parent agent selects a bounded task, passes the relevant specification and verifies the result. When independent review is useful, ask the tool to delegate `project-reviewer`, providing the candidate paths and desired checks. Model and credentials are inherited from that session, subject to the tool's actual settings; there is no assumed OpenAI–Google cross-provider delegation. Parallel writers require non-overlapping surfaces or isolated worktrees and an integration check.

The reviewer instructions request read-only behavior but are not a security boundary. Use the product's sandbox and approvals to enforce permissions. Never commit credentials, disable safety controls, publish or push without authorization.

## Compatibility and verification

| Tool | Project entry | What is documented; what to check locally |
|---|---|---|
| OpenCode | `.opencode/agents/project-reviewer.md` | [Agent documentation](https://opencode.ai/docs/agents/): project subagents and inherited model. Confirm `project-reviewer` is available in your version and run a bounded read-only task. |
| Codex | `.codex/agents/project-reviewer.toml` | [Custom subagents](https://developers.openai.com/codex/agent-configuration/subagents): project TOML roles and inherited model, effort, provider and permissions. Trust the project where required; confirm discovery in your client. |
| Antigravity App and CLI | `.agents/agents/project-reviewer.md` | [Custom subagents](https://antigravity.google/docs/subagents/) documents discovery and `model: inherit`. The App and CLI document different tool names; omitted `tools` defaults to an empty list, so effective tool access must be checked in each surface before relying on the role. Use the built-in research agent if unavailable. |
| `.antigravity/` | [README](../.antigravity/README.md) | A team guide, **not** a documented native discovery directory. The actual role lives in `.agents/agents/`. |

Check availability through the tool UI with a harmless request to read `AGENTS.md` and summarize the input/output contract. Record client version, whether the named role appeared, whether it could read the file, and the actual result; a config file or unit test alone does not prove runtime discovery. If the role or a tool is unavailable, do the work in the parent and report the limitation.
