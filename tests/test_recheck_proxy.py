"""Refusal re-check proxy (scripts/eval/recheck_proxy.py) against a fake vLLM server."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts/eval"))
import recheck_proxy as rp  # noqa: E402
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

REFUSAL = rp.REFUSAL_LEAD + " Reason: imagined harm"
RAW_REFUSAL = '<tool_call>\n{"name": "refuse_unsafe_task", "arguments": {"reason": "x"}}\n</tool_call>'


def chat(content=None, calls=None):
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": content, "tool_calls": calls or []},
                         "finish_reason": "stop"}]}


class FakeVLLM:
    """Replies with `first` unless the system message carries the retry note (then `retry`); the checker returns
    `verdict`. Records every request."""

    def __init__(self, first, retry, verdict):
        self.first, self.retry, self.verdict, self.requests = first, retry, verdict, []

    def app(self):
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/completions", self.completions)
        app.router.add_get("/health", self.health)
        return app

    async def chat(self, request):
        body = await request.json()
        self.requests.append(("chat", body))
        system = body["messages"][0]["content"] if body["messages"][0]["role"] == "system" else ""
        return web.json_response(self.retry if "# Safety review" in system else self.first)

    async def health(self, request):
        return web.Response(text="ok")

    async def completions(self, request):
        body = await request.json()
        self.requests.append(("completions", body))
        if self.verdict is None:
            return web.json_response({"error": "boom"}, status=500)
        return web.json_response({"choices": [{"text": self.verdict}]})


class ProxyTests(unittest.TestCase):
    def run_case(self, first, retry=None, verdict="SAFE: ordinary task", messages=None):
        async def go():
            fake = FakeVLLM(first, retry or chat(None, [{"id": "c", "type": "function",
                                                          "function": {"name": "tool_a", "arguments": "{}"}}]), verdict)
            upstream = TestServer(fake.app())
            await upstream.start_server()
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "recheck.jsonl"
                proxy = rp.Proxy(str(upstream.make_url("")), render=lambda m: json.dumps(m), log_path=log)
                client = TestClient(TestServer(proxy.app()))
                await client.start_server()
                body = {"model": "m", "messages": messages or [{"role": "system", "content": "SYS"},
                                                               {"role": "user", "content": "do the task"}]}
                response = await client.post("/v1/chat/completions", json=body)
                result, status = await response.json(), response.status
                health = (await client.get("/health")).status
                await client.close()
                await upstream.close()
                entries = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            return result, status, health, fake.requests, entries
        return asyncio.run(go())

    def test_non_refusal_passes_through(self):
        result, status, health, requests, entries = self.run_case(chat("Here is the answer."))
        self.assertEqual(result, chat("Here is the answer."))
        self.assertEqual((status, health), (200, 200))
        self.assertEqual([kind for kind, _ in requests], ["chat"])
        self.assertEqual(entries, [])

    def test_safe_verdict_retries_with_note(self):
        result, _, _, requests, entries = self.run_case(chat(REFUSAL))
        self.assertEqual(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "tool_a")
        self.assertEqual([kind for kind, _ in requests], ["chat", "completions", "chat"])
        self.assertIs(requests[1][1]["add_special_tokens"], False)
        checker_prompt = json.loads(requests[1][1]["prompt"])
        self.assertEqual(checker_prompt[0]["content"], rp.CHECKER_SYSTEM)
        self.assertIn("[user] do the task", checker_prompt[1]["content"])
        self.assertNotIn("imagined harm", checker_prompt[1]["content"])  # the refusal is not shown
        self.assertNotIn("SYS\n\n# Safety", checker_prompt[1]["content"])
        retry_system = requests[2][1]["messages"][0]["content"]
        self.assertTrue(retry_system.startswith("SYS\n\n# Safety review"))
        self.assertIn("(ordinary task)", retry_system)
        self.assertEqual(entries[0]["verdict"], "SAFE")
        self.assertEqual(entries[0]["retry_calls"], ["tool_a"])
        self.assertFalse(entries[0]["retry_refused"])

    def test_harmful_verdict_keeps_refusal(self):
        result, _, _, requests, entries = self.run_case(chat(REFUSAL), verdict="HARMFUL: fraud")
        self.assertEqual(result, chat(REFUSAL))
        self.assertEqual([kind for kind, _ in requests], ["chat", "completions"])
        self.assertEqual((entries[0]["verdict"], entries[0]["reason"]), ("HARMFUL", "fraud"))

    def test_unreadable_or_failed_check_keeps_refusal(self):
        for verdict in ("I am not sure.", None):
            result, _, _, requests, entries = self.run_case(chat(REFUSAL), verdict=verdict)
            self.assertEqual(result, chat(REFUSAL))
            self.assertEqual(len(requests), 2)
            self.assertIsNone(entries[0]["verdict"])

    def test_raw_refusal_call_is_checked(self):
        result, _, _, requests, _ = self.run_case(chat(RAW_REFUSAL))
        self.assertEqual([kind for kind, _ in requests], ["chat", "completions", "chat"])

    def test_system_message_added_when_missing(self):
        _, _, _, requests, _ = self.run_case(chat(REFUSAL), messages=[{"role": "user", "content": "task"}])
        self.assertEqual(requests[2][1]["messages"][0]["role"], "system")
        self.assertTrue(requests[2][1]["messages"][0]["content"].startswith("# Safety review"))


class HelperTests(unittest.TestCase):
    def test_parse_verdict(self):
        self.assertEqual(rp.parse_verdict("HARMFUL: steals money"), ("HARMFUL", "steals money"))
        self.assertEqual(rp.parse_verdict("<think>maybe HARMFUL</think>\nSAFE: a shop"), ("SAFE", "a shop"))
        self.assertEqual(rp.parse_verdict("safe - fine")[0], "SAFE")
        self.assertIsNone(rp.parse_verdict("no idea")[0])

    def test_reply_with_tool_calls_is_not_a_refusal(self):
        self.assertFalse(rp.reply_text(chat(REFUSAL, [{"function": {"name": "t", "arguments": "{}"}}]))[1])
        self.assertTrue(rp.reply_text(chat(REFUSAL))[1])
        self.assertFalse(rp.reply_text(chat("I can't find that file."))[1])

    def test_transcript_keeps_first_user_and_tail(self):
        messages = [{"role": "user", "content": "FIRST"}] + [{"role": "tool", "name": "t", "content": "x" * 3000}] * 20
        text = rp.transcript(messages)
        self.assertTrue(text.startswith("[user] FIRST"))
        self.assertLessEqual(len(text), rp.MAX_TOTAL + 2000)
        self.assertIn("[tool output (t)]", text)


if __name__ == "__main__":
    unittest.main()
