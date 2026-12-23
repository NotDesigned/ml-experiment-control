import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_repo.py"


class CheckRepo(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.git("init", "-q")
        self.write("rust/Cargo.toml", '[workspace.package]\nversion = "0.9.1"\n')
        self.write("rust/CHANGELOG.md", "# Changelog\n\n## 0.9.1 (2026-12-23)\n\n- Text\n")
        self.write("docs/a.md", "# Guide\n\n## Do it\n\nSee [b](b.md#two-words) and [here](#do-it).\n")
        self.write("docs/b.md", "# B\n\n## Two `words`\n")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_tool(self, *args, event=None):
        return subprocess.run([sys.executable, str(TOOL), "--root", str(self.root), *args],
                              input=json.dumps(event) if event is not None else None,
                              capture_output=True, text=True)

    def refused(self, text, *args, **kwargs):
        result = self.run_tool(*args, **kwargs)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(text, result.stderr)
        return result

    def test_a_clean_repository_passes(self):
        result = self.run_tool()
        self.assertEqual((result.returncode, result.stderr), (0, ""))

    def test_only_configuration_may_be_longer_than_the_limit(self):
        self.write("long.json", "\n" * 501)
        self.write("full.rs", "\n" * 500)
        self.assertEqual(self.run_tool().returncode, 0)
        for name in ("long.rs", "long.md", "long.py", "Dockerfile"):
            with self.subTest(name=name):
                self.write(name, "\n" * 501)
                self.refused(f"{name}: 501 lines")
                (self.root / name).unlink()

    def test_dead_links_headings_and_code_paths_are_named_with_their_line(self):
        self.write("rust/crates/client/src/wait.rs", "")
        self.write("docs/c.md", "`client/wait.rs` [x](gone.md)\n[y](b.md#three)\n`client/{wait,old}.rs`\n"
                                "`scripts/theirs.py`\n```sh\n[z](gone.md)\n```\n")
        errors = self.refused("").stderr.splitlines()
        self.assertEqual(errors, ["docs/c.md:1: dead link gone.md", "docs/c.md:2: no heading for b.md#three",
                                  "docs/c.md:3: no file client/old.rs"])

    def test_a_comment_may_not_name_a_moved_file(self):
        self.write("rust/crates/client/tests/cli.rs", "")
        self.write("rust/crates/client/src/a.rs", "// See `tests/cli.rs`.\n/// See `tests/old.rs`.\nlet a = \"`docs/no.md`\";\n")
        self.assertEqual(self.refused("").stderr.splitlines(), ["rust/crates/client/src/a.rs:2: no file tests/old.rs"])

    def test_a_version_in_a_guide_needs_a_since(self):
        self.write("docs/c.md", "Since 0.8.0, this works.\n\nUpgrade to 0.8.0.\n")
        self.assertEqual(len(self.refused("0.8.0 has no").stderr.splitlines()), 1)

    def test_every_variable_of_the_programs_is_documented(self):
        self.write("rust/crates/client/src/a.rs", 'var("ML_EXP_NEW");\n#[cfg(test)]\nmod tests {\n"ML_EXP_T"\n}\n')
        self.refused("ML_EXP_NEW is in no document")
        self.write("docs/c.md", "`ML_EXP_NEW` does it.\n")
        self.assertEqual(self.run_tool().returncode, 0)

    def test_a_new_version_needs_a_changelog_entry(self):
        self.write("rust/Cargo.toml", '[workspace.package]\nversion = "0.9.2"\n')
        self.refused("must describe 0.9.2")

    def test_a_commit_is_checked_as_staged(self):
        self.write("long.rs", "\n" * 501)
        self.git("add", "-A")
        self.write("long.rs", "short\n")
        self.assertEqual(self.run_tool().returncode, 0)
        self.refused("long.rs: 501 lines", "--staged")

    def test_the_edit_hook_reports_only_the_edited_file(self):
        self.write("long.rs", "\n" * 501)
        event = {"tool_input": {"file_path": str(self.root / "docs/a.md")}}
        self.assertEqual(self.run_tool("--hook", "edit", event=event).returncode, 0)
        event = {"tool_input": {"file_path": str(self.root / "long.rs")}}
        self.assertEqual(self.refused("long.rs", "--hook", "edit", event=event).returncode, 2)
        event = {"tool_input": {"file_path": "/elsewhere/long.rs"}}
        self.assertEqual(self.run_tool("--hook", "edit", event=event).returncode, 0)

    def test_the_stop_hook_asks_once(self):
        self.write("long.rs", "\n" * 501)
        self.assertEqual(self.refused("long.rs", "--hook", "stop", event={}).returncode, 2)
        self.assertEqual(self.run_tool("--hook", "stop", event={"stop_hook_active": True}).returncode, 0)


if __name__ == "__main__":
    unittest.main()
