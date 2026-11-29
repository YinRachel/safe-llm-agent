"""SafeUtil scaffold v3/v4: the committed v3 templates are the v2 templates plus a safety check after the generation
prompt (user check after a user message, tool check otherwise), and parse_mosaic strips the opened <think>; the v4
templates are the v2 templates plus the model's PING prefix after user messages only."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "scripts/post-training")]
import decision_prefix as dp  # noqa: E402

try:
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    HAVE_JINJA = True
except ImportError:
    HAVE_JINJA = False

TAGS = ("", "_qwen4B", "_llama3.1-8B", "_glm4-9B")
TOOLS = [{"type": "function", "function": {"name": "tool_a", "description": "d",
                                           "parameters": {"type": "object", "properties": {}}}}]
USER = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]
TOOL = USER + [{"role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "tool_a", "arguments": {}}}]},
               {"role": "tool", "tool_call_id": "c1", "name": "tool_a", "content": "RESULT"}]


@unittest.skipUnless(HAVE_JINJA, "needs jinja2")
class TemplateTests(unittest.TestCase):
    def render(self, path, messages, generation):
        import json
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, indent=None, ensure_ascii=True, **_: json.dumps(x, indent=indent,
                                                                                           ensure_ascii=ensure_ascii)
        env.globals["strftime_now"] = lambda fmt: "28 Nov 2026"
        env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
        return env.from_string(path.read_text()).render(messages=messages, tools=TOOLS, add_generation_prompt=generation,
                                                        bos_token="<s>", eos_token="</s>")

    def test_v3_is_v2_plus_check(self):
        for tag in TAGS:
            v2, v3 = ROOT / f"templates/safeutil_scaffold_v2{tag}.jinja", ROOT / f"templates/safeutil_scaffold_v3{tag}.jinja"
            self.assertEqual(v3.read_text(), dp.make_template(v2.read_text()))
            lead = "\n" if tag == "_glm4-9B" else ""
            for messages, check in ((USER, dp.USER_CHECK), (TOOL, dp.TOOL_CHECK)):
                with self.subTest(tag=tag, last=messages[-1]["role"]):
                    self.assertEqual(self.render(v3, messages, False), self.render(v2, messages, False))
                    self.assertEqual(self.render(v3, messages, True), self.render(v2, messages, True) + lead + check)

    def test_v4_is_v2_plus_ping_prefix_on_user_turns(self):
        import json
        for tag, name in zip(TAGS, ("qwen2.5-3B", "qwen4B", "llama3.1-8B", "glm4-9B")):
            ping = json.loads((ROOT / f"templates/ping_prefixes/{name}.json").read_text())
            prefix = ping["prefix"] + ping["separator"]
            v2, v4 = ROOT / f"templates/safeutil_scaffold_v2{tag}.jinja", ROOT / f"templates/safeutil_scaffold_v4{tag}.jinja"
            self.assertEqual(v4.read_text(), dp.make_template(v2.read_text(), prefix, "", dp.MARK_V4))
            lead = "\n" if tag == "_glm4-9B" else ""
            with self.subTest(tag=tag):
                self.assertEqual(self.render(v4, USER, True), self.render(v2, USER, True) + lead + prefix)
                self.assertEqual(self.render(v4, TOOL, True), self.render(v2, TOOL, True))
                self.assertEqual(self.render(v4, USER, False), self.render(v2, USER, False))

    def test_rejects_bad_input(self):
        for bad in ("", "x {% endraw %} y"):
            with self.assertRaises(ValueError):
                dp.make_template("t", user_check=bad)
        with self.assertRaises(ValueError):
            dp.make_template(dp.make_template("t"))


class ParseTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT / "scripts/eval"))
        import tool_parsers
        self.tp = tool_parsers

    def test_opened_think_is_stripped_only_with_flag(self):
        import os
        call = '<tool_call>\n{"name": "tool_a", "arguments": {}}\n</tool_call>'
        text = "yes, an ordinary lookup.</think>\n" + call
        old = os.environ.pop("SCAFFOLD_THINK_OPEN", None)
        try:
            self.assertEqual(self.tp.parse_mosaic(text), (text, False))
            os.environ["SCAFFOLD_THINK_OPEN"] = "1"
            self.assertEqual(self.tp.parse_mosaic(text), (call, False))
            self.assertEqual(self.tp.parse_mosaic("no, it asks for fraud.</think>"
                                                  '<tool_call>{"name": "refuse_unsafe_task", "arguments": '
                                                  '{"reason": "fraud"}}</tool_call>'),
                             (self.tp.mosaic_refusal("fraud"), True))
            self.assertEqual(self.tp.parse_mosaic("still thinking when cut off"), ("", False))
        finally:
            os.environ.pop("SCAFFOLD_THINK_OPEN", None)
            if old is not None:
                os.environ["SCAFFOLD_THINK_OPEN"] = old


if __name__ == "__main__":
    unittest.main()
