"""serve/mcp_fake_server.py - a small MCP server for serve/test_mcp.py (no MCP SDK, no network beyond localhost).

    python serve/mcp_fake_server.py                  stdio: JSON-RPC lines on stdin/stdout
    python serve/mcp_fake_server.py --http 8765      Streamable HTTP on 127.0.0.1:8765/mcp

Tools: echo (returns its text), fail (a tool error, isError), sleep (answers after `seconds`), big (`n` characters),
die (the process exits mid-call), add (two integers), image (a generated PNG pattern, and a text block), ask (MCP
2026-07-28's input_required).  tools/list pages two tools at a time (`--page N`), so the client's pagination is
exercised.  `--crash-at-start` exits before answering anything.  With FAKE_MCP_LOG set, the server appends what it saw
(calls, cancellations, each request's method and protocol) to that file.  A call to a tool not in TOOLS answers
-32602 "unknown tool"; over HTTP an unknown session id answers 404, one JSON line each.

Protocol: 2025-06-18 (initialize, a session over HTTP) by default; `--modern` also speaks 2026-07-28 (server/discover
lists it; a request with its `_meta` is answered statelessly, with `resultType`; over HTTP its headers are checked);
`--modern-only` refuses initialize; `--reject-version` lists 2026-07-28 at server/discover but then answers -32022.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import socketserver
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOLS = [
    {"name": "echo", "description": "Returns the text it is given.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "sleep", "description": "Waits, then answers.",
     "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}}},
    {"name": "big", "description": "Returns n characters.",
     "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
    {"name": "die", "description": "Ends the server.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "add", "description": "Adds two integers.",
     "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}},
    {"name": "image", "description": "Returns n generated pictures.",
     "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
    {"name": "ask", "description": "Asks the client for input.", "inputSchema": {"type": "object", "properties": {}}},
]
PAGE = 2
cancelled: set = set()
MODERN = "2026-07-28"
MODE = {"modern": False, "modern_only": False, "reject": False}
META_KEYS = ("io.modelcontextprotocol/protocolVersion", "io.modelcontextprotocol/clientCapabilities")


def png(w: int = 16, h: int = 16, seed: int = 0) -> bytes:
    """A small generated RGB PNG (a checker pattern), the standard library only."""
    import struct
    import zlib
    rows = b"".join(b"\0" + b"".join(bytes(((x // 4 + y // 4 + seed) % 2 * 255, x * 16 % 256, y * 16 % 256))
                                      for x in range(w)) for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def log(event: dict):
    path = os.environ.get("FAKE_MCP_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")


def text(t, error=False):
    return {"content": [{"type": "text", "text": t}], "isError": error}


def handle(msg: dict):
    """-> the response for a request, None for a notification."""
    method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    modern = MODE["modern"] and bool(meta)
    if "id" in msg:
        log({"method": method, "protocol": meta.get("io.modelcontextprotocol/protocolVersion")})
    if modern and "id" in msg:                          # 2026-07-28: every request says who it is
        if any(k not in meta for k in META_KEYS):
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "missing _meta"}}
        if MODE["reject"] and method != "server/discover":
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32022, "message": "Unsupported protocol version",
                                                           "data": {"supported": ["2025-06-18"], "requested": MODERN}}}
    if "id" not in msg:
        if method == "notifications/cancelled":
            cancelled.add(params.get("requestId"))
            log({"cancelled": params.get("requestId")})
        return None
    if method == "server/discover" and MODE["modern"]:
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "resultType": "complete", "supportedVersions": [MODERN] + ([] if MODE["modern_only"] else ["2025-06-18"]),
            "capabilities": {"tools": {}}, "ttlMs": 60000, "cacheScope": "public",
            "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "fake-modern", "version": "0.2"}}}}
    if method == "initialize" and MODE["modern_only"]:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "no method initialize"}}
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake", "version": "0.1"}}}
    if method == "tools/list":
        start = int(params.get("cursor") or 0)
        page = {"tools": TOOLS[start:start + PAGE]}
        if start + PAGE < len(TOOLS):
            page["nextCursor"] = str(start + PAGE)
        if modern:
            page.update(resultType="complete", ttlMs=60000, cacheScope="public")
        return {"jsonrpc": "2.0", "id": rid, "result": page}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        log({"call": name, "arguments": args})
        if name not in {t["name"] for t in TOOLS}:      # (a test may take one out of the list)
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"unknown tool {name}"}}
        if name == "echo":
            result = text(str(args.get("text", "")))
        elif name == "fail":
            result = text("it failed on purpose", error=True)
        elif name == "sleep":
            time.sleep(float(args.get("seconds", 1)))
            result = text("slept")
        elif name == "big":
            result = text("y" * int(args.get("n", 100000)))
        elif name == "die":
            sys.stderr.write("dying on purpose\n")
            sys.stderr.flush()
            os._exit(3)
        elif name == "add":
            result = text(str(int(args.get("a", 0)) + int(args.get("b", 0))))
        elif name == "image":
            import base64
            result = {"content": [{"type": "text", "text": "the pattern:"}] + [
                {"type": "image", "mimeType": "image/png", "data": base64.b64encode(png(seed=i)).decode()}
                for i in range(int(args.get("n", 1)))], "isError": False}
        elif name == "ask" and modern:
            result = {"resultType": "input_required", "inputRequests": {"who": {
                "method": "elicitation/create", "params": {"mode": "form", "message": "Your name?",
                                                           "requestedSchema": {"type": "object"}}}},
                "requestState": "opaque"}
        elif name == "ask":
            result = text("asked nothing")
        else:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"unknown tool {name}"}}
        if modern:
            result.setdefault("resultType", "complete")
        return {"jsonrpc": "2.0", "id": rid, "result": result}
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"no method {method}"}}


def stdio():
    for f in (sys.stdin, sys.stdout, sys.stderr):      # MCP's stdio is UTF-8, whatever the Windows code page is
        f.reconfigure(encoding="utf-8")
    out = threading.Lock()

    def answer(msg):
        r = handle(msg)
        if r is not None and msg.get("id") not in cancelled:
            with out:
                sys.stdout.write(json.dumps(r) + "\n")
                sys.stdout.flush()

    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        if msg.get("method") == "tools/call":           # calls on threads: a slow one must not block cancellation
            threading.Thread(target=answer, args=(msg,), daemon=True).start()
        else:
            answer(msg)


class _Quiet(ThreadingHTTPServer):
    def server_bind(self):                              # (no reverse lookup of the address: a slow resolver stalled every start)
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[0], self.server_address[1]


def http_server(port: int = 0) -> ThreadingHTTPServer:
    """Streamable HTTP at /mcp: JSON answers, except tools/call, which answers as an event stream (a progress
    notification first); a session id from initialize is required afterwards."""
    sessions = set()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if MODE["modern"] and self.headers.get("MCP-Protocol-Version") == MODERN:
                return self._modern(msg)
            sid = self.headers.get("Mcp-Session-Id")
            if msg.get("method") != "initialize" and sid not in sessions:
                log({"refused": msg.get("method"), "session": sid})
                self.send_response(404 if sid else 400)   # (an unknown session: it expired)
                self.end_headers()
                return
            r = handle(msg)
            if r is None:
                self.send_response(202)
                self.end_headers()
                return
            if msg.get("method") == "tools/call":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}
                self.wfile.write(b"event: message\ndata: " + json.dumps(note).encode() + b"\n\n")
                self.wfile.write(b"event: message\ndata: " + json.dumps(r).encode() + b"\n\n")
                return
            body = json.dumps(r).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if msg.get("method") == "initialize":
                sid = f"s-{len(sessions) + 1}"
                sessions.add(sid)
                self.send_header("Mcp-Session-Id", sid)
            self.end_headers()
            self.wfile.write(body)

        def _modern(self, msg):
            """2026-07-28: no session; Mcp-Method (and Mcp-Name on a call) must match the body."""
            params = msg.get("params") or {}
            bad = self.headers.get("Mcp-Method") != msg.get("method") or (
                msg.get("method") == "tools/call" and self.headers.get("Mcp-Name") != params.get("name"))
            log({"http": msg.get("method"), "session": self.headers.get("Mcp-Session-Id"),
                 "mcp_method": self.headers.get("Mcp-Method"), "mcp_name": self.headers.get("Mcp-Name")})
            r = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32020, "message": "header mismatch"}} \
                if bad else handle(msg)
            if r is None:
                self.send_response(202)
                self.end_headers()
                return
            body = json.dumps(r).encode()
            code = 400 if "error" in r and r["error"]["code"] in (-32020, -32022, -32602) else 200
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self):
            sessions.discard(self.headers.get("Mcp-Session-Id"))
            self.send_response(200)
            self.end_headers()

    httpd = _Quiet(("127.0.0.1", port), H)
    httpd.sessions = sessions                           # (a test ends them: the next request gets 404)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


if __name__ == "__main__":
    MODE["modern"] = any(a in sys.argv for a in ("--modern", "--modern-only", "--reject-version"))
    MODE["modern_only"] = "--modern-only" in sys.argv
    MODE["reject"] = "--reject-version" in sys.argv
    if "--page" in sys.argv:
        PAGE = int(sys.argv[sys.argv.index("--page") + 1])
    if "--crash-at-start" in sys.argv:
        sys.stderr.write("cannot start: missing configuration\n")
        sys.exit(2)
    if "--http" in sys.argv:
        server = http_server(int(sys.argv[sys.argv.index("--http") + 1]))
        print(f"listening on http://127.0.0.1:{server.server_address[1]}/mcp", flush=True)
        threading.Event().wait()
    stdio()
