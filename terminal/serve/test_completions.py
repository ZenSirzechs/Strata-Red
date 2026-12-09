"""serve/test_completions.py - tests for POST /v1/completions and POST /completion."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve import qwen4_kind  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402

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

    def test_stop_type_and_stopping_word(self):
        for options, reason, word, expected in (
            ({"n_predict": 20}, "eos", "", "hello world!"),
            ({"n_predict": 2}, "limit", "", "he"),
            ({"n_predict": 20, "stop": ["other", "world"]}, "word", "world", "hello "),
        ):
            for stream in (False, True):
                with self.subTest(reason=reason, stream=stream):
                    code, raw = self._post("/completion", {"prompt": "Hi", "stream": stream, **options})
                    self.assertEqual(code, 200)
                    parts = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: ")] \
                        if stream else [json.loads(raw)]
                    self.assertEqual("".join(part["content"] for part in parts), expected)
                    last = parts[-1]
                    self.assertTrue(last["stop"])
                    self.assertEqual(last["stop_type"], reason)
                    self.assertEqual(last["stopping_word"], word)
                    self.assertEqual(last["stopped_eos"], reason == "eos")
                    self.assertEqual(last["stopped_limit"], reason == "limit")

    def test_tokenize_and_detokenize(self):
        code, raw = self._post("/tokenize", {"content": "aé<|im_end|>", "with_pieces": True, "add_special": True})
        self.assertEqual(code, 200)
        pieces = json.loads(raw)["tokens"]
        self.assertEqual(pieces, [{"id": 97, "piece": "a"}, {"id": 195, "piece": [195]},
                                  {"id": 169, "piece": [169]}, {"id": 257, "piece": "<|im_end|>"}])
        ids = [piece["id"] for piece in pieces]
        code, raw = self._post("/tokenize", {"content": "aé<|im_end|>"})
        self.assertEqual((code, json.loads(raw)), (200, {"tokens": ids}))
        code, raw = self._post("/detokenize", {"tokens": ids})
        self.assertEqual((code, json.loads(raw)), (200, {"content": "aé<|im_end|>"}))
        for bad in ([True], [-1], [99999], ["4"]):
            self.assertEqual(self._post("/detokenize", {"tokens": bad})[0], 400)
        self.assertEqual(self._post("/tokenize", {"content": "x", "with_pieces": 1})[0], 400)

    def test_tokenize_model_bos_and_eos_preferences(self):
        with patch.multiple(self.tok, create=True, special_ids={"bos": 256, "tokenizer.ggml.eos_token_id": 257},
                            add_bos_token=True, add_eos_token=True):
            code, raw = self._post("/tokenize", {"content": "a", "add_special": True})
            self.assertEqual((code, json.loads(raw)), (200, {"tokens": [256, 97, 257]}))

    def test_qwen4_seed_and_dry_keys_on_both_routes(self):
        opts = {"temperature": 1.5, "seed": 42, "dry_multiplier": 3, "dry_sequence_breakers": []}
        for path, body in (
            ("/completion", {"prompt": "Hi", "n_predict": 16}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16}),
        ):
            with patch.object(self.svc, "family", "qwen4"), patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
                for seed in (42, 0):
                    self.assertEqual(self._post(path, {**body, **opts, "seed": seed})[0], 200)
                    sampling = generate.call_args.args[2]
                    keys = StrataEngine.sampling_keys(sampling)
                    self.assertIn(f"seed={seed}", keys.split())
                    self.assertIn("dry_multiplier=3.0", keys.split())
                    self.assertIn("dry_base=1.75", keys.split())
                    self.assertIn("dry_allowed_length=2", keys.split())
                    self.assertIn("dry_penalty_last_n=-1", keys.split())
                self.assertEqual(self._post(path, {**body, "dry_multiplier": 1, "dry_sequence_breakers": ":"})[0], 400)
                self.assertEqual(self._post(path, body)[0], 200)
                self.assertNotIn("dry_", StrataEngine.sampling_keys(generate.call_args.args[2]))

    def test_dry_breakers_include_overlapping_token_pieces(self):
        class Tokenizer:
            tokens = (b"abc", b"abcde", b"def", b"f!", b"def!")

            def token_bytes(self, token):
                return self.tokens[token]

            def encode(self, text):
                raw = text.encode()
                return [self.tokens.index(raw)] if raw in self.tokens else list(raw)

        self.assertEqual(qwen4_kind.dry_breaker_ids(Tokenizer(), (b"cdef!",)), "0,4;1,3")

    def test_empty_prompt_returns_400(self):
        code, _ = self._post("/v1/completions", {"prompt": ""})
        self.assertEqual(code, 400)


if __name__ == "__main__":
    unittest.main()
