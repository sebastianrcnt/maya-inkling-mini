"""serve/test_mcp.py - tools from MCP servers (serve/mcp.py) and the web app's tool loop, against the mock engine and
the fake MCP server in serve/mcp_fake_server.py (no GPU, no pack, no MCP SDK).

    python -m unittest serve.test_mcp -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mcp_fake_server as fake  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpCancelled, McpHub, hub_from_config  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "serve" / "mcp_fake_server.py")
CTX = 8192


def stdio(*args, **extra):
    return {"command": sys.executable, "args": [FAKE, *args], **extra}


def call_script(name, **params):
    """The model's text for one tool call, as Qwen's template asks for it."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"</think>\n\nLet me check.\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class ScriptedEngine(MockEngine):
    """A mock engine with one script per call (the last one repeats): a tool call first, then the answer."""

    def __init__(self, tok, scripts, max_context=CTX, delay_s=0.0):
        super().__init__(tok, list(scripts), max_context=max_context, delay_s=delay_s)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def prompt_text(self, i):
        return bytes(t for t in self.prompts[i] if t < 256).decode("utf-8", "replace")


# ------------------------------------------------------------------------------------------------ the client
class Client(unittest.TestCase):
    """The stdio client against the fake server: start, pagination, calls, errors, crashes, timeouts, the cap."""

    @classmethod
    def setUpClass(cls):
        cls.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        cls.log.close()
        os.environ["FAKE_MCP_LOG"] = cls.log.name
        cls.hub = McpHub({"fake": stdio(), "paged": stdio("--page", "4"), "broken": stdio("--crash-at-start"),
                          "missing": {"command": "strata-no-such-program"}},
                         {"timeout_s": 1.5, "max_result_chars": 1000})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(cls.log.name)

    def test_initialize_and_list_every_page(self):
        s = self.hub.servers["fake"]
        self.assertEqual(s.status, "ready")
        self.assertEqual(s.info["name"], "fake")
        self.assertEqual(s.info["protocol"], "2025-06-18")
        want = [t["name"] for t in fake.TOOLS]
        self.assertEqual([t["name"] for t in s.tools], want)         # 3 pages of 2
        self.assertEqual([t["name"] for t in self.hub.servers["paged"].tools], want)   # 2 pages of 4

    def test_namespaced_openai_tools(self):
        tools = self.hub.openai_tools()
        names = [t["function"]["name"] for t in tools]
        self.assertIn("fake__echo", names)
        self.assertIn("paged__echo", names)
        echo = next(t for t in tools if t["function"]["name"] == "fake__echo")
        self.assertEqual(echo["type"], "function")
        self.assertEqual(echo["function"]["parameters"]["properties"]["text"]["type"], "string")

    def test_a_server_that_fails_is_left_out(self):
        for name, why in (("broken", "missing configuration"), ("missing", "could not start")):
            with self.subTest(name=name):
                s = self.hub.servers[name]
                self.assertEqual(s.status, "failed")
                self.assertIn(why, s.error)
                self.assertFalse([t for t in self.hub.template_tools() if t["name"].startswith(name + "__")])
        st = {s["name"]: s for s in self.hub.status()["servers"]}
        self.assertEqual(st["broken"]["status"], "failed")
        self.assertEqual(st["fake"]["status"], "ready")

    def test_call(self):
        self.hub.routes()
        r = self.hub.call("fake__echo", {"text": "hello wörld"})
        self.assertEqual((r["ok"], r["text"], r["server"], r["tool"]), (True, "hello wörld", "fake", "echo"))
        self.assertEqual(self.hub.call("fake__add", {"a": 2, "b": 40})["text"], "42")

    def test_errors_become_text(self):
        self.hub.routes()
        r = self.hub.call("fake__fail", {})                         # the tool's own error (isError)
        self.assertFalse(r["ok"])
        self.assertEqual(r["text"], "error: it failed on purpose")
        r = self.hub.call("nobody__nothing", {})                    # not a tool at all
        self.assertTrue(r["text"].startswith("error: there is no tool"))
        # a JSON-RPC error from the server
        s = self.hub.servers["fake"]
        with self.assertRaises(Exception) as ctx:
            s.call("no-such-tool", {}, 5)
        self.assertIn("unknown tool", str(ctx.exception))

    def test_timeout(self):
        self.hub.routes()
        t0 = time.monotonic()
        r = self.hub.call("fake__sleep", {"seconds": 5})
        self.assertLess(time.monotonic() - t0, 4)
        self.assertFalse(r["ok"])
        self.assertIn("timed out after 1.5 s", r["text"])
        self.assertEqual(self.hub.call("fake__echo", {"text": "still here"})["text"], "still here")

    def test_truncation(self):
        self.hub.routes()
        r = self.hub.call("fake__big", {"n": 50000})
        self.assertTrue(r["ok"])
        self.assertTrue(r["truncated"])
        self.assertEqual(r["chars"], 50000)
        self.assertTrue(r["text"].startswith("y" * 1000 + "\n\n[... truncated"))
        self.assertIn("50,000 characters", r["text"])
        self.assertLess(len(r["text"]), 1200)

    def test_crash_mid_call_then_restart(self):
        hub = McpHub({"solo": stdio()}, {"timeout_s": 5})
        hub.start(wait=True)
        try:
            hub.routes()
            r = hub.call("solo__die", {})
            self.assertFalse(r["ok"])
            self.assertIn("the server stopped", r["text"])
            self.assertIn("dying on purpose", r["text"])
            self.assertEqual(hub.servers["solo"].status, "stopped")
            self.assertIn("solo__echo", hub.routes())                # its tools stay: the next call restarts it
            self.assertEqual(hub.call("solo__echo", {"text": "back"})["text"], "back")
            self.assertEqual(hub.servers["solo"].status, "ready")
        finally:
            hub.close()

    def test_cancel(self):
        self.hub.routes()
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        t0 = time.monotonic()
        with self.assertRaises(McpCancelled):
            self.hub.call("fake__sleep", {"seconds": 1.2}, cancel)
        self.assertLess(time.monotonic() - t0, 1.0)
        time.sleep(0.3)
        seen = [json.loads(line) for line in Path(self.log.name).read_text().splitlines()]
        self.assertTrue(any("cancelled" in e for e in seen), seen)   # notifications/cancelled reached the server


class HttpClient(unittest.TestCase):
    """Streamable HTTP: JSON answers, an event-stream answer, the session id."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = fake.http_server(0)
        url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/mcp"
        cls.hub = McpHub({"web": {"url": url}, "down": {"url": "http://127.0.0.1:9/mcp"}}, {"timeout_s": 1.5})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_list_and_call(self):
        s = self.hub.servers["web"]
        self.assertEqual(s.status, "ready", s.error)
        self.assertEqual(len(s.tools), len(fake.TOOLS))             # pages, with the session id on each request
        self.assertEqual(s.transport.session, "s-1")
        self.hub.routes()
        self.assertEqual(self.hub.call("web__echo", {"text": "over http"})["text"], "over http")   # event stream
        self.assertEqual(self.hub.call("web__fail", {})["text"], "error: it failed on purpose")

    def test_timeout_and_unreachable(self):
        self.hub.routes()
        r = self.hub.call("web__sleep", {"seconds": 4})
        self.assertIn("timed out", r["text"])
        self.assertEqual(self.hub.servers["down"].status, "failed")
        self.assertIn("could not reach", self.hub.servers["down"].error)


class Robust(unittest.TestCase):
    """An expired session (one retry), an unknown tool (the list again), the periodic refresh, the stable order."""

    def setUp(self):
        self.saved = list(fake.TOOLS)
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.httpd = fake.http_server(0)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/mcp"
        self.hub = None

    def tearDown(self):
        fake.TOOLS[:] = self.saved
        if self.hub:
            self.hub.close()
        self.httpd.shutdown()
        self.httpd.server_close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(self.log.name)

    def hub_of(self, servers, **settings):
        self.hub = McpHub(servers, {"timeout_s": 5, **settings})
        self.hub.start(wait=True)
        self.hub.routes()
        return self.hub

    def calls(self, name):
        return [json.loads(x) for x in Path(self.log.name).read_text().splitlines() if f'"call": "{name}"' in x]

    def test_expired_session_retried_once(self):
        hub = self.hub_of({"web": {"url": self.url}})
        self.httpd.sessions.clear()                                    # the server forgot the session
        r = hub.call("web__echo", {"text": "again"})
        self.assertEqual((r["ok"], r["text"]), (True, "again"))
        self.assertEqual(len(self.calls("echo")), 1)                  # it ran once: the 404 ran nothing
        self.assertIn('"refused": "tools/call"', Path(self.log.name).read_text())   # (it was refused first)

    def test_other_failures_are_not_retried(self):
        hub = self.hub_of({"web": {"url": self.url}}, timeout_s=1.0)
        r = hub.call("web__sleep", {"seconds": 3})
        self.assertIn("timed out", r["text"])
        time.sleep(2.5)
        self.assertEqual(len(self.calls("sleep")), 1)

    def test_unknown_tool_refreshes_the_list(self):
        hub = self.hub_of({"web": {"url": self.url}})
        fake.TOOLS[:] = [t for t in fake.TOOLS if t["name"] != "add"]   # the server dropped a tool
        r = hub.call("web__add", {"a": 1, "b": 2})
        self.assertFalse(r["ok"])
        self.assertIn("unknown tool", r["text"])                    # the model gets the error as before
        for _ in range(100):
            if "web__add" not in hub.routes():
                break
            time.sleep(0.05)
        self.assertNotIn("web__add", hub.routes())                  # ... and the next turn the new list
        self.assertIn("web__echo", hub.routes())

    def test_periodic_refresh(self):
        hub = self.hub_of({"web": {"url": self.url}}, tools_refresh_s=0.5)
        s = hub.servers["web"]
        before = s.tools
        time.sleep(2.2)
        self.assertIs(s.tools, before)                              # unchanged: the same list kept
        fake.TOOLS.append({"name": "extra", "description": "new", "inputSchema": {"type": "object"}})
        for _ in range(60):
            if "web__extra" in hub.routes():
                break
            time.sleep(0.1)
        self.assertIn("web__extra", hub.routes())

    def test_ttl_from_the_server(self):
        hub = self.hub_of({"m": stdio("--modern")})
        self.assertEqual(hub.servers["m"].ttl_s, 60.0)              # (the fake's ttlMs: 60000)

    def test_stable_order(self):
        a = McpHub({"zeta": stdio(), "alpha": stdio("--page", "4")}, {"timeout_s": 5})
        a.start(wait=True)
        try:
            names = [t["name"] for t in a.template_tools()]
        finally:
            a.close()
        want = [f"{srv}__{n}" for srv in ("alpha", "zeta") for n in sorted(t["name"] for t in fake.TOOLS)]
        self.assertEqual(names, want)


class Config(unittest.TestCase):
    def test_both_spellings_and_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "claude_desktop_config.json")
            Path(path).write_text(json.dumps({"mcpServers": {"b": {"url": "http://x/mcp"}, "a": stdio()}}),
                                  encoding="utf-8")
            hub = hub_from_config({"mcp_servers": {"a": {"command": "old"}},
                                   "mcpServers": {"c": stdio(), "off": {"command": "x", "disabled": True}},
                                   "mcp": {"timeout_s": 5, "max_result_chars": 100, "max_rounds": 3}}, path)
            self.assertEqual(sorted(hub.servers), ["a", "b", "c"])
            self.assertEqual(hub.servers["a"].cfg["command"], sys.executable)   # the file wins a name clash
            self.assertEqual(hub.servers["b"].kind, "http")
            self.assertEqual((hub.settings["timeout_s"], hub.settings["max_result_chars"], hub.settings["max_rounds"]),
                             (5.0, 100, 3))
        self.assertIsNone(hub_from_config({}))
        self.assertEqual(McpHub({}).settings["max_result_chars"], 20000)

    def test_bad_entries_stop_the_start(self):
        for cfg in ({"mcp_servers": {"x": {}}}, {"mcp_servers": {"x": {"command": "a", "args": "b"}}},
                    {"mcp_servers": ["x"]}, {"mcpServers": {"x": {"url": "http://a", "type": "sse"}}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"timeout_s": 0}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"max_rounds": 1.5}}):
            with self.subTest(cfg=cfg), self.assertRaises(SystemExit):
                hub_from_config(cfg)
        with self.assertRaises(SystemExit):
            hub_from_config({}, os.path.join(tempfile.gettempdir(), "strata-no-such-mcp.json"))


# ------------------------------------------------------------------------------------------------ 2026-07-28
def http_fake(*args):
    """The fake server over HTTP in its own process (its protocol mode is process-wide): (process, url)."""
    import subprocess
    p = subprocess.Popen([sys.executable, FAKE, "--http", "0", *args], stdout=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    return p, line.split("listening on ", 1)[1].strip()


class Modern(unittest.TestCase):
    """MCP 2026-07-28 next to 2025-06-18 in one hub: server/discover picks the era per server; stateless requests with
    `_meta`, Mcp-Method / Mcp-Name over HTTP, no session; -32022 falls back; input_required becomes a tool error."""

    @classmethod
    def setUpClass(cls):
        cls.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        cls.log.close()
        os.environ["FAKE_MCP_LOG"] = cls.log.name
        cls.legacy_httpd = fake.http_server(0)
        cls.proc, url = http_fake("--modern-only")
        cls.hub = McpHub({"new": stdio("--modern-only"), "dual": stdio("--modern"), "old": stdio(),
                          "reject": stdio("--reject-version"), "web_new": {"url": url},
                          "web_old": {"url": f"http://127.0.0.1:{cls.legacy_httpd.server_address[1]}/mcp"}},
                         {"timeout_s": 3})
        cls.hub.start(wait=True)
        cls.hub.routes()

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        cls.proc.kill()
        cls.proc.wait()
        cls.proc.stdout.close()
        cls.legacy_httpd.shutdown()
        cls.legacy_httpd.server_close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(cls.log.name)

    def seen(self):
        return [json.loads(line) for line in Path(self.log.name).read_text().splitlines()]

    def test_each_server_in_its_era(self):
        protocols = {n: (s.status, s.info.get("protocol")) for n, s in self.hub.servers.items()}
        self.assertEqual(protocols, {"new": ("ready", "2026-07-28"), "dual": ("ready", "2026-07-28"),
                                     "old": ("ready", "2025-06-18"), "reject": ("ready", "2025-06-18"),
                                     "web_new": ("ready", "2026-07-28"), "web_old": ("ready", "2025-06-18")})
        for n, s in self.hub.servers.items():
            self.assertEqual(len(s.tools), len(fake.TOOLS), n)           # every page, either way
        self.assertEqual(self.hub.servers["new"].info["name"], "fake-modern")
        self.assertIsNone(self.hub.servers["web_new"].transport.session)
        self.assertEqual(self.hub.servers["web_old"].transport.session, "s-1")

    def test_calls_in_both_eras(self):
        for n in ("new", "dual", "old", "reject", "web_new", "web_old"):
            with self.subTest(server=n):
                r = self.hub.call(f"{n}__echo", {"text": f"hi {n}"})
                self.assertEqual((r["ok"], r["text"]), (True, f"hi {n}"))
        seen = self.seen()
        modern_calls = [e for e in seen if e.get("method") == "tools/call" and e.get("protocol") == "2026-07-28"]
        self.assertGreaterEqual(len(modern_calls), 3)                    # new, dual, web_new: with _meta
        self.assertFalse([e for e in seen if e.get("method") == "initialize" and e.get("protocol")])
        http = [e for e in seen if "http" in e]
        self.assertTrue(http and all(e["session"] is None and e["mcp_method"] == e["http"] for e in http), http)
        self.assertIn({"http": "tools/call", "session": None, "mcp_method": "tools/call", "mcp_name": "echo"}, http)
        self.assertFalse([e for e in http if e["http"] == "initialize"])

    def test_input_required_becomes_a_tool_error(self):
        for n in ("new", "web_new"):
            r = self.hub.call(f"{n}__ask", {})
            self.assertEqual((r["ok"], r["text"]), (False, "error: the tool asked for input Maya cannot provide"))
        self.assertEqual(self.hub.call("old__ask", {})["text"], "asked nothing")

    def test_cancel(self):
        for n in ("new", "web_new"):
            cancel = threading.Event()
            threading.Timer(0.3, cancel.set).start()
            t0 = time.monotonic()
            with self.assertRaises(McpCancelled):
                self.hub.call(f"{n}__sleep", {"seconds": 1.5}, cancel)
            self.assertLess(time.monotonic() - t0, 1.2)
        time.sleep(0.3)
        self.assertTrue(any("cancelled" in e for e in self.seen()))      # stdio: notifications/cancelled
        self.assertEqual(self.hub.call("web_new__add", {"a": 1, "b": 2})["text"], "3")


class Images(unittest.TestCase):
    """Pictures in a tool result: shown to the model up to the caps, named otherwise."""

    def test_caps(self):
        hub = McpHub({"fake": stdio("--modern")}, {"max_images": 1})
        hub.start(wait=True)
        try:
            hub.routes()
            r = hub.call("fake__image", {"n": 2})
            self.assertEqual(len(r["images"]), 1)
            self.assertTrue(r["images"][0].startswith("data:image/png;base64,iVBORw0KGgo"))
            self.assertIn("[image 1 (image/png", r["text"])
            self.assertIn("not shown to the model]", r["text"])           # the second: over the count
            self.assertEqual(r["content"][0], {"type": "text", "text": r["text"]})
            self.assertEqual(r["content"][1], {"type": "image", "source": r["images"][0]})
            hub.settings["max_image_bytes"] = 100                       # over the size: today's placeholder
            r = hub.call("fake__image", {"n": 1})
            self.assertEqual((r["images"], r["content"]), ([], r["text"]))
            self.assertIn("not shown to the model]", r["text"])
        finally:
            hub.close()


# ------------------------------------------------------------------------------------------------ the tool loop
class ToolLoop(unittest.TestCase):
    """The web app's chat (`"strata_mcp": true`): the model calls an MCP tool, the server runs it and the model
    answers with its result; plain API requests never see the MCP tools."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.hub = McpHub({"fake": stdio(), "broken": stdio("--crash-at-start")},
                          {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(self.log.name)

    def start(self, *scripts, delay_s=0.0):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts), delay_s=delay_s)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body, headers=None, stream=True):
        body = {"model": "m", "messages": [{"role": "user", "content": "check it"}], "stream": stream, **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                text = r.read().decode()
                return r.status, text
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    @staticmethod
    def chunks(text):
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]

    def test_tool_call_then_answer(self):
        self.start(call_script("fake__echo", text="hello from the tool"), "</think>\n\nThe tool said hello.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start", "call", "result"])
        self.assertEqual(mcp[1]["arguments"], {"text": "hello from the tool"})
        self.assertEqual((mcp[1]["server"], mcp[1]["tool"]), ("fake", "echo"))
        self.assertEqual((mcp[2]["ok"], mcp[2]["text"]), (True, "hello from the tool"))
        self.assertEqual(len({m["id"] for m in mcp}), 1)
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in cs)
        self.assertEqual(content, "Let me check.The tool said hello.")
        self.assertFalse([c for c in cs if c["choices"][0]["delta"].get("tool_calls")])   # nothing for the client to run
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(self.engine.prompts), 2)
        first, second = self.engine.prompt_text(0), self.engine.prompt_text(1)
        self.assertIn('"name": "fake__echo"', first)                 # the MCP tools are in the prompt
        self.assertNotIn("broken__", first)                          # the server that failed is left out
        self.assertIn("<function=fake__echo>\n<parameter=text>\nhello from the tool\n</parameter>", second)
        self.assertIn("<tool_response>\nhello from the tool\n</tool_response>", second)
        self.assertEqual(cs[-1]["usage"]["prompt_tokens"], len(self.engine.prompts[1]))

    def test_image_reaches_the_model(self):
        import contextlib

        class Vision:
            owed = False

            def __init__(self, directory):
                self.dir, self.sources = directory, []

            def active(self):
                return contextlib.nullcontext()

            def encode(self, source):
                self.sources.append(source)
                path = self.dir / f"image-{len(self.sources)}.sve"
                path.write_bytes(bytes([len(self.sources)]))
                return path, 3

        self.start(call_script("fake__image", n=1), "</think>\n\nA checker pattern.")
        with tempfile.TemporaryDirectory() as d:
            self.svc.vision = Vision(Path(d))
            code, text = self.post({"strata_mcp": True})
            self.assertEqual(code, 200, text)
            mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
            self.assertEqual(mcp[-1].get("images"), 1)
            self.assertEqual(len(self.svc.vision.sources), 1)          # the vision path ran on the tool's picture
            self.assertTrue(self.svc.vision.sources[0].startswith("data:image/png;base64,iVBORw0KGgo"))
            second = self.engine.prompt_text(1)
            response = second.split("<tool_response>", 1)[1].split("</tool_response>", 1)[0]
            self.assertIn("the pattern:", response)
            self.assertIn("attached below", response)
            expanded = ByteTokenizer().decode(self.engine.prompts[1])
            self.assertIn("<|vision_start|>" + "<|image_pad|>" * 3 + "<|vision_end|>", expanded)   # its 3 tokens

    def test_non_stream(self):
        self.start(call_script("fake__add", a=2, b=3), "</think>\n\n5.")
        code, text = self.post({"strata_mcp": True}, stream=False)
        self.assertEqual(code, 200, text)
        msg = json.loads(text)["choices"][0]["message"]
        self.assertEqual(msg["content"], "Let me check.5.")
        self.assertEqual(msg["strata_mcp"][-1]["text"], "5")

    def test_plain_requests_get_no_mcp_tools(self):
        self.start(call_script("fake__echo", text="x"), "</think>\n\nnever")
        code, text = self.post({})
        self.assertEqual(code, 200, text)
        self.assertNotIn("fake__echo", self.engine.prompt_text(0))
        cs = self.chunks(text)
        self.assertFalse([c for c in cs if "strata_mcp" in c])
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "tool_calls")   # returned to the client as always
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn('"call"', Path(self.log.name).read_text())    # nothing ran
        for req in ({"strata_mcp": "yes"}, {"strata_mcp": 1}):         # only a real true opts in
            self.post(req)
            self.assertNotIn("fake__echo", self.engine.prompt_text(-1))

    def test_own_tools_still_go_to_the_client(self):
        own = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
            "q": {"type": "string"}}}}}]
        self.start(call_script("lookup", q="x"), "</think>\n\nnever")
        code, text = self.post({"strata_mcp": True, "tools": own})
        cs = self.chunks(text)
        calls = [tc for c in cs for tc in c["choices"][0]["delta"].get("tool_calls") or []]
        self.assertEqual(calls[0]["function"]["name"], "lookup")
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn('"name": "lookup"', self.engine.prompt_text(0))
        self.assertIn('"name": "fake__echo"', self.engine.prompt_text(0))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_tool_error_is_a_result(self):
        self.start(call_script("fake__fail"), "</think>\n\nIt failed.")
        code, text = self.post({"strata_mcp": True})
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual((mcp[-1]["ok"], mcp[-1]["text"]), (False, "error: it failed on purpose"))
        self.assertIn("<tool_response>\nerror: it failed on purpose\n</tool_response>", self.engine.prompt_text(1))
        self.assertEqual(self.chunks(text)[-1]["choices"][0]["finish_reason"], "stop")

    def test_truncated_for_the_model(self):
        self.start(call_script("fake__big", n=3000), "</think>\n\nLong.")
        self.post({"strata_mcp": True})
        second = self.engine.prompt_text(1)
        self.assertIn("y" * 500 + "\n\n[... truncated: the tool returned 3,000 characters", second)
        self.assertNotIn("y" * 501, second)

    def test_max_rounds(self):
        self.start(call_script("fake__echo", text="again"))          # the model never stops calling
        code, text = self.post({"strata_mcp": True})
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual(len(self.engine.prompts), 3)                # 2 rounds of tools, then the limit
        self.assertEqual(sum(m["event"] == "call" for m in mcp), 2)
        self.assertIn({"event": "limit", "max_rounds": 2}, mcp)
        self.assertTrue(mcp[-1].get("skipped"))
        self.assertEqual(self.chunks(text)[-1]["choices"][0]["finish_reason"], "stop")

    def test_stop_during_a_tool(self):
        """Closing the connection while a slow tool runs stops the tool (notifications/cancelled) and the loop."""
        self.start(call_script("fake__sleep", seconds=8), "</think>\n\nnever")
        body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True, "strata_mcp": True}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30)
        for raw in r:
            if b'"event": "call"' in raw:
                break
        r.close()                                                    # the web app's Stop aborts the fetch
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6 and "cancelled" not in Path(self.log.name).read_text():
            time.sleep(0.1)
        self.assertIn("cancelled", Path(self.log.name).read_text())
        self.assertLess(time.monotonic() - t0, 6)
        time.sleep(0.5)
        self.assertEqual(len(self.engine.prompts), 1)                # no second round
        self.assertFalse(self.svc.status["busy"])

    def test_only_from_the_app_s_own_page(self):
        self.start("</think>\n\nhi")
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
            headers={"Content-Type": "text/plain"})                  # a cross-site "simple" request
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 415)
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(self.engine.prompts, [])
        host = self.base.split("://", 1)[1]
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://" + host})
        self.assertEqual(code, 200)

    def test_get_mcp(self):
        self.start("</think>\n\nhi")
        with urllib.request.urlopen(self.base + "/mcp", timeout=10) as r:
            st = json.loads(r.read())
        servers = {s["name"]: s for s in st["servers"]}
        self.assertEqual(servers["fake"]["status"], "ready")
        self.assertEqual(servers["fake"]["transport"], "stdio")
        self.assertIn("fake__echo", [t["name"] for t in servers["fake"]["tools"]])
        self.assertEqual(servers["broken"]["status"], "failed")
        self.assertIn("missing configuration", servers["broken"]["error"])
        self.assertEqual(st["tools"], len(fake.TOOLS))
        self.assertEqual(st["settings"]["max_rounds"], 2)
        self.svc.api_key = "k"
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + "/mcp", timeout=10)
        self.svc.api_key = ""


class Reload(unittest.TestCase):
    """POST /v1/mcp/reload (and SIGHUP): the config read again; servers added, removed, restarted, left alone."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cfg = Path(self.dir.name) / "run.json"
        self.httpd = self.svc = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        hub = self.svc and (self.svc.mcp or self.svc.mcp_hub)
        if hub:
            hub.close()
        self.dir.cleanup()

    def write(self, servers, **mcp):
        self.cfg.write_text(json.dumps({"mcp_servers": servers, **({"mcp": mcp} if mcp else {})}), encoding="utf-8")

    def start(self, servers, **mcp):
        self.write(servers, **mcp)
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, ["</think>\n\nhi"])
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.config_path = str(self.cfg)
        self.svc.mcp = hub_from_config(json.loads(self.cfg.read_text()))
        self.svc.mcp.start(wait=True)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def reload(self, headers=None):
        req = urllib.request.Request(self.base + "/v1/mcp/reload", data=b"", method="POST", headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_diff(self):
        self.start({"keep": stdio(), "change": stdio(), "drop": stdio()})
        hub = self.svc.mcp
        keep, change, drop = (hub.servers[n] for n in ("keep", "change", "drop"))
        keep_pid = keep.transport.proc.pid
        self.write({"keep": stdio(), "change": stdio("--page", "4"), "new": stdio()}, max_rounds=3)
        code, out = self.reload()
        self.assertEqual(code, 200)
        self.assertEqual(out["reload"], {"added": ["new"], "removed": ["drop"], "restarted": ["change"],
                                         "unchanged": ["keep"]})
        self.assertIs(self.svc.mcp, hub)                              # the same hub, the engine untouched
        self.assertIs(hub.servers["keep"], keep)
        self.assertEqual(hub.servers["keep"].transport.proc.pid, keep_pid)
        self.assertIsNot(hub.servers["change"], change)
        self.assertNotIn("drop", hub.servers)
        hub.wait(20)
        self.assertEqual({s["name"]: s["status"] for s in self.svc.mcp.status()["servers"]},
                         {"keep": "ready", "change": "ready", "new": "ready"})
        self.assertEqual(hub.settings["max_rounds"], 3)
        for _ in range(100):                                          # the removed one closes (nothing in progress)
            if drop.transport.proc.poll() is not None:
                break
            time.sleep(0.05)
        self.assertIsNotNone(drop.transport.proc.poll())
        self.assertIsNotNone(change.transport.proc.poll())
        self.assertEqual(hub.call("new__echo", {"text": "hi"})["text"], "hi")
        self.assertTrue(hub.call("drop__echo", {"text": "hi"})["text"].startswith("error: there is no tool"))
        self.assertEqual(self.engine.prompts, [])

    def test_a_call_in_progress_finishes(self):
        self.start({"slow": stdio()}, timeout_s=10)
        hub, res = self.svc.mcp, {}
        hub.routes()
        t = threading.Thread(target=lambda: res.update(hub.call("slow__sleep", {"seconds": 1})))
        t.start()
        time.sleep(0.3)
        self.write({})
        code, out = self.reload()
        self.assertEqual((code, out["reload"]["removed"], out["servers"]), (200, ["slow"], []))
        self.assertIsNone(self.svc.mcp)                               # none left: the chat has no MCP tools
        t.join(10)
        self.assertTrue(res["ok"], res)
        self.write({"back": stdio()})                                 # and a later reload adds to the kept hub
        code, out = self.reload()
        self.assertEqual(out["reload"]["added"], ["back"])
        self.assertIsNotNone(self.svc.mcp)

    def test_past_the_grace_a_call_ends_with_an_error(self):
        self.start({"slow": stdio()}, timeout_s=10)
        hub, res = self.svc.mcp, {}
        hub.routes()
        t = threading.Thread(target=lambda: res.update(hub.call("slow__sleep", {"seconds": 5})))
        t.start()
        time.sleep(0.3)
        self.write({}, timeout_s=0.3)                                 # grace: the new timeout_s
        t0 = time.monotonic()
        self.assertEqual(self.reload()[0], 200)
        t.join(10)
        self.assertLess(time.monotonic() - t0, 4)
        self.assertFalse(res["ok"])
        self.assertIn("stopped", res["text"])

    def test_bad_config_and_auth(self):
        self.start({"keep": stdio()})
        keep = self.svc.mcp.servers["keep"]
        self.cfg.write_text(json.dumps({"mcp_servers": {"x": {"args": []}}}), encoding="utf-8")
        code, out = self.reload()
        self.assertEqual(code, 400)
        self.assertIn("needs \"command\"", out["error"]["message"])
        self.assertIs(self.svc.mcp.servers["keep"], keep)             # left as it was
        self.cfg.write_text("{", encoding="utf-8")
        self.assertEqual(self.reload()[0], 400)
        self.svc.api_key = "k"
        self.assertEqual(self.reload()[0], 401)
        self.write({"keep": stdio()})
        code, out = self.reload({"Authorization": "Bearer k"})
        self.assertEqual((code, out["reload"]["unchanged"]), (200, ["keep"]))

    def test_sighup(self):
        import signal
        from serve import server as S
        if not hasattr(signal, "SIGHUP"):
            self.skipTest("no SIGHUP here")
        self.start({"keep": stdio()})
        old = {sig: signal.getsignal(sig) for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
        stop = threading.Event()
        os.environ["MAYA_SIGHUP"] = "reload"
        try:
            S._SIGHUP_RELOAD[0], S._STARTING[0] = self.svc.reload_mcp, False
            S.stop_signals(stop)
            self.write({"keep": stdio(), "new": stdio()})
            os.kill(os.getpid(), signal.SIGHUP)
            for _ in range(100):
                if "new" in self.svc.mcp.servers:
                    break
                time.sleep(0.05)
            self.assertIn("new", self.svc.mcp.servers)
            self.assertFalse(stop.is_set())                           # it reloaded; it did not stop
        finally:
            del os.environ["MAYA_SIGHUP"]
            S._SIGHUP_RELOAD[0], S._STARTING[0] = None, True
            for sig, h in old.items():
                signal.signal(sig, h)


class NoServers(unittest.TestCase):
    def test_opt_in_without_servers_is_a_plain_chat(self):
        tok = ByteTokenizer()
        svc = Service(ScriptedEngine(tok, ["</think>\n\nhi"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            with urllib.request.urlopen(base + "/mcp", timeout=10) as r:
                self.assertEqual(json.loads(r.read()), {"servers": [], "tools": 0})
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(
                {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "hi")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
