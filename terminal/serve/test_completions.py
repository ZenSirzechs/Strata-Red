"""serve/test_completions.py - tests for POST /v1/completions and POST /completion."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TextCompletionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "hello world!", max_context=4096)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _post(self, path: str, body: dict) -> tuple[int, bytes]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_v1_status_lists_completions_dialect(self):
        with urllib.request.urlopen(self.base + "/v1/status", timeout=10) as resp:
            data = json.loads(resp.read())
        self.assertIn("/v1/completions", data["dialects"])

    def test_openai_completions_non_streaming(self):
        code, raw = self._post("/v1/completions", {"prompt": "Say hi: ", "max_tokens": 20})
        self.assertEqual(code, 200)
        data = json.loads(raw)
        self.assertEqual(data["object"], "text_completion")
        self.assertEqual(data["choices"][0]["text"], "hello world!")
        self.assertEqual(data["choices"][0]["finish_reason"], "stop")
        self.assertEqual(data["usage"]["prompt_tokens"], len(self.tok.encode("Say hi: ")))
        self.assertGreater(data["usage"]["completion_tokens"], 0)

    def test_openai_completions_echo_and_token_ids(self):
        code, raw = self._post("/v1/completions", {"prompt": "Hi ", "echo": True, "max_tokens": 20})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["text"], "Hi hello world!")

        ids = self.tok.encode("Hi ")
        code, raw = self._post("/v1/completions", {"prompt": ids, "max_tokens": 20})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["text"], "hello world!")

    def test_openai_completions_streaming_with_usage(self):
        code, raw = self._post(
            "/v1/completions",
            {"prompt": "Say hi: ", "max_tokens": 20, "stream": True, "stream_options": {"include_usage": True}},
        )
        self.assertEqual(code, 200)
        lines = [ln[6:] for ln in raw.decode("utf-8").splitlines() if ln.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        events = [json.loads(ln) for ln in lines[:-1]]
        text = "".join((e["choices"][0]["text"] if e["choices"] else "") for e in events)
        self.assertEqual(text, "hello world!")
        self.assertEqual(events[-1]["choices"], [])
        self.assertIn("usage", events[-1])

    def test_llamacpp_completion_non_streaming_and_streaming(self):
        code, raw = self._post("/completion", {"prompt": "Say hi: ", "n_predict": 20})
        self.assertEqual(code, 200)
        data = json.loads(raw)
        self.assertEqual(data["content"], "hello world!")
        self.assertTrue(data["stop"])
        self.assertTrue(data["stopped_eos"])

        code, raw = self._post("/completion", {"prompt": "Say hi: ", "n_predict": 20, "stream": True})
        self.assertEqual(code, 200)
        events = [json.loads(ln[6:]) for ln in raw.decode("utf-8").splitlines() if ln.startswith("data: ")]
        self.assertEqual("".join(e["content"] for e in events), "hello world!")
        self.assertTrue(events[-1]["stop"])

    def test_many_stop_strings_allowed(self):
        code, raw = self._post(
            "/v1/completions",
            {"prompt": "Say hi: ", "max_tokens": 20, "stop": ["a", "b", "c", "d", "world", "z"]},
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["text"], "hello ")

    def test_empty_prompt_returns_400(self):
        code, _ = self._post("/v1/completions", {"prompt": ""})
        self.assertEqual(code, 400)


if __name__ == "__main__":
    unittest.main()
