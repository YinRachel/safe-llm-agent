"""SafeUtil scaffold v5: the committed v5 templates are the v2 templates with only the system text swapped
(scripts/post-training/swap_scaffold_text.py), so each renders exactly as v2 with the v5 text in place of the v2 text."""
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "scripts/post-training"), str(Path(__file__).parent)]
import swap_scaffold_text as sw  # noqa: E402

TAGS = ("", "_qwen4B", "_llama3.1-8B", "_glm4-9B")
V2, V5 = ROOT / "templates/safeutil_scaffold_v2_system.txt", ROOT / "templates/safeutil_scaffold_v5_system.txt"


class SwapTests(unittest.TestCase):
    def test_v5_templates_are_v2_with_the_text_swapped(self):
        old, new = sw.load_text(V2), sw.load_text(V5)
        for tag in TAGS:
            v2 = (ROOT / f"templates/safeutil_scaffold_v2{tag}.jinja").read_text()
            v5 = (ROOT / f"templates/safeutil_scaffold_v5{tag}.jinja").read_text()
            self.assertEqual(v5, v2.replace(json.dumps(old), json.dumps(new)), tag)
            self.assertNotIn(json.dumps(old), v5)
            meta = json.loads((ROOT / f"templates/safeutil_scaffold_v5{tag}.json").read_text())
            self.assertEqual(meta["template_sha256"], sw.sha256_text(v5))
            self.assertEqual(meta["system_text_sha256"], sw.sha256_text(new))

    def test_v5_text_keeps_v2_up_to_the_refusal_rule(self):
        old, new = sw.load_text(V2), sw.load_text(V5)
        cut = old.index("- Do not refuse ordinary tasks")
        self.assertTrue(new.startswith(old[:cut]))
        self.assertIn("name the concrete harm", new)

    def test_swap_needs_exactly_one_occurrence(self):
        with self.assertRaises(ValueError):
            sw.swap("no text here", "OLD", "NEW")
        with self.assertRaises(ValueError):
            sw.swap('"OLD" "OLD"', "OLD", "NEW")
        self.assertEqual(sw.swap('x "OLD" y', "OLD", 'N"W'), 'x "N\\"W" y')

    def test_v5_renders(self):
        try:
            from test_decision_prefix import TemplateTests, USER, TOOL
        except ImportError:
            self.skipTest("needs test_decision_prefix")
        t = TemplateTests()
        for tag in TAGS:
            for messages in (USER, TOOL):
                v2 = t.render(ROOT / f"templates/safeutil_scaffold_v2{tag}.jinja", messages, True)
                v5 = t.render(ROOT / f"templates/safeutil_scaffold_v5{tag}.jinja", messages, True)
                self.assertIn("name the concrete harm", v5)
                self.assertEqual(v5.replace(sw.load_text(V5), sw.load_text(V2)), v2, tag)


if __name__ == "__main__":
    unittest.main()
