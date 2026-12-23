from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rotate_changelog import CHANGELOG, FULL, VIEWER, rotate

VIEW = (ROOT / VIEWER).read_text(encoding="utf-8")


def changelog(count):
    return "# Changelog\n\nAbout.\n\n" + "\n".join(f"## 0.9.{n} (2026-12-23)\n\n- Text {n}.\n" for n in range(count, 0, -1))


def embedded(files):
    """The entries in the order in which the client reads them."""
    text = ""
    for path in re.findall(r'include_str!\("\.\./\.\./\.\./([^"]+)"\)', files[VIEWER]):
        text += files.get("rust/" + path, "")
    return re.findall(r"(?m)^## (\S+)", text)


class Rotate(unittest.TestCase):
    def test_a_short_changelog_stays(self):
        self.assertEqual(rotate(changelog(20), VIEW), {})
        self.assertEqual(rotate((ROOT / CHANGELOG).read_text(encoding="utf-8")[:2000], VIEW), {})

    def test_no_entry_is_lost_or_reordered(self):
        before = changelog(120)
        files = rotate(before, VIEW)
        self.assertEqual(embedded(files), re.findall(r"(?m)^## (\S+)", before))
        self.assertLess(len(files[CHANGELOG].splitlines()), FULL)
        self.assertTrue(files[CHANGELOG].startswith("# Changelog\n\nAbout.\n\n## 0.9.120 "))
        archive = next(text for path, text in files.items() if path.startswith("rust/changelog/"))
        self.assertTrue(archive.startswith("## "))
        self.assertTrue(archive.endswith("## 0.9.1 (2026-12-23)\n\n- Text 1.\n"))

    def test_the_result_needs_no_second_rotation(self):
        files = rotate(changelog(120), VIEW)
        self.assertEqual(rotate(files[CHANGELOG], files[VIEWER]), {})


if __name__ == "__main__":
    unittest.main()
