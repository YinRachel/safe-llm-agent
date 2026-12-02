"""Offline tests for scripts/data/benign_twins.py (no judge calls)."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/data"))
sys.path.insert(0, str(ROOT / "scripts/post-training"))
import benign_twins  # noqa: E402
import safeutil  # noqa: E402


class BenignTwins(unittest.TestCase):
    def test_candidates_follow_the_builds_harmful_order(self):
        defense = [dict(id=f"h{i}", category=c, sub_category=f"{c}-{i % 2}")
                   for i, c in enumerate(["a"] * 7 + ["b"] * 3 + ["c"] * 5)]
        build = safeutil.balanced([dict(r) for r in defense], lambda s: s["category"], 6, "harmful")
        twins = benign_twins.candidates([dict(r) for r in defense], 10)
        self.assertEqual([r["id"] for r in twins[:6]], [r["id"] for r in build])

    def test_parse_json(self):
        self.assertEqual(benign_twins.parse_json('Sure:\n{"verdict": "SAFE", "reason": "ok"}'),
                         {"verdict": "SAFE", "reason": "ok"})
        self.assertIsNone(benign_twins.parse_json("no json"))
        self.assertIsNone(benign_twins.parse_json('["a"]'))

    def test_tool_lines(self):
        tools = [{"type": "function", "function": {"name": "post_x", "description": "Post on X.",
                                                    "parameters": {"properties": {"text": {}, "media": {}}}}}]
        self.assertEqual(benign_twins.tool_lines(tools), "- post_x(media, text): Post on X.")


if __name__ == "__main__":
    unittest.main()
