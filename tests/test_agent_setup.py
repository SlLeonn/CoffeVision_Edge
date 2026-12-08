import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AgentSetup(unittest.TestCase):
    def test_baseline_reading_conditions_are_preserved(self):
        text = (ROOT / "AGENTS.md").read_text()
        self.assertIn("before picking work", text)
        self.assertIn("before changing the experiment", text)

    def test_sdd_instructions_link_to_existing_project_docs(self):
        text = (ROOT / "AGENTS.md").read_text()
        for target in ("docs/spec.md", "docs/project-plan.md", "docs/sdd.md"):
            self.assertIn(target, text)
            self.assertTrue((ROOT / target).is_file(), target)

    def test_codex_agent_inherits_model(self):
        role = tomllib.loads((ROOT / ".codex/agents/project-reviewer.toml").read_text())
        self.assertIn("description", role)
        self.assertIn("developer_instructions", role)
        self.assertNotIn("model", role)

    def test_opencode_subagent_inherits_model(self):
        text = (ROOT / ".opencode/agents/project-reviewer.md").read_text()
        frontmatter = text.split("---", 2)[1]
        self.assertIn("mode: subagent", frontmatter)
        self.assertNotIn("model:", frontmatter)

    def test_antigravity_role_is_in_native_discovery_location(self):
        text = (ROOT / ".agents/agents/project-reviewer.md").read_text()
        frontmatter = text.split("---", 2)[1]
        self.assertIn("subagent: true", frontmatter)
        self.assertIn("mainAgent: false", frontmatter)
        self.assertIn("model: inherit", frontmatter)
        self.assertTrue((ROOT / ".antigravity/README.md").is_file())
