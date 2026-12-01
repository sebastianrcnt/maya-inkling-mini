"""serve/test_ik2_sampling.py - min_p and the penalties on the ik2 engine (which reads none of them): dropped, and the
answer says so ("warnings"); other engines get them as before.

    python -m unittest serve.test_ik2_sampling -v
"""
import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


class Recording(MockEngine):
    def __init__(self, tok, kind):
        super().__init__(tok, "</think>\n\nhi", max_context=8192)
        self.info = {"engine_kind": kind} if kind else {}
        self.seen = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen.append(dict(sampling or {}))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Ik2Sampling(unittest.TestCase):
    def start(self, kind):
        tok = ByteTokenizer()
        self.eng = Recording(tok, kind)
        self.svc = Service(self.eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, stream=False, **extra):
        body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 0.7, "stream": stream,
                **extra}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode()
        if not stream:
            return json.loads(text)
        return [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: {")]

    def test_dropped_with_a_warning(self):
        self.start("ik2")
        out = self.post(min_p=0.05, presence_penalty=0.5, repetition_penalty=1.1, top_k=20)
        self.assertIn("min_p, presence_penalty, repetition_penalty", out["warnings"][0])
        seen = self.eng.seen[-1]
        self.assertFalse({"min_p", "presence_penalty", "repetition_penalty"} & set(seen))
        self.assertEqual((seen["temperature"], seen["top_k"]), (0.7, 20))     # the rest as before
        chunks = self.post(stream=True, frequency_penalty=0.3)
        self.assertIn("frequency_penalty", chunks[-1]["warnings"][0])

    def test_neutral_values_say_nothing(self):
        self.start("ik2")
        out = self.post(min_p=0, presence_penalty=0, frequency_penalty=0.0, repetition_penalty=1)
        self.assertNotIn("warnings", out)

    def test_other_engines_unchanged(self):
        self.start(None)
        out = self.post(min_p=0.05, presence_penalty=0.5)
        self.assertNotIn("warnings", out)
        self.assertEqual((self.eng.seen[-1]["min_p"], self.eng.seen[-1]["presence_penalty"]), (0.05, 0.5))


if __name__ == "__main__":
    unittest.main()
