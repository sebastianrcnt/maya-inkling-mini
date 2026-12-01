"""serve/mcp.py - tools from MCP (Model Context Protocol) servers for the web app's chats.

The user lists servers in the run config (`"mcp_servers"`, or Claude Desktop's `"mcpServers"` block pasted as is) or
in a separate file (`--mcp-config`).  Each one is either a program Maya starts (`command`, `args`, `env`, `cwd`:
the stdio transport, newline-delimited JSON-RPC 2.0 on its stdin/stdout) or an address (`url`, `headers`: the
Streamable HTTP transport, JSON-RPC POSTed, answered as JSON or as an event stream).  Both are implemented here with
the standard library only; no MCP SDK is needed.

`McpHub` owns every configured server: it starts them in the background when the server starts, offers their tools to
the model as OpenAI function tools named `<server>__<tool>` (two servers may both have a `search`), and routes a call
back to the server that has it.  A server that does not start is left out with one log line; the chat works without
it.  A server that stops later (a crash) is started again on its next call.

Two protocol eras, chosen per server at its start: `server/discover` first - a server that lists 2026-07-28 is used
the stateless way (no initialize, no session; every request carries its version, capabilities and client in `_meta`,
HTTP POSTs name their method in headers); any other answer, an error or none, falls back to 2025-06-18's initialize and
session, as before.  A 2026-07-28 server that later rejects the version (-32022) is started again the old way.

Tool results reach the model as text: the MCP content blocks joined, capped at `max_result_chars` (a directory tree or
a web page can be megabytes, far more than a context holds) with a note saying so.  A failed call - the tool's own
error, a crash, a timeout - becomes a result that starts with "error:", so the model can react instead of the chat
breaking.
"""
from __future__ import annotations

import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PROTOCOL = "2025-06-18"               # the MCP revision Strata asks for; the server's answer is used as given
MODERN = "2026-07-28"                 # the stateless revision, used with a server whose server/discover lists it
CLIENT_INFO = {"name": "maya", "title": "Maya", "version": "1"}
UNSUPPORTED_VERSION = -32022          # (2026-07-28's UnsupportedProtocolVersionError)


def modern_meta() -> dict:
    """The `_meta` every 2026-07-28 request carries: no handshake, so each one says who asks and what it can do."""
    return {"io.modelcontextprotocol/protocolVersion": MODERN, "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": {"name": CLIENT_INFO["name"], "version": CLIENT_INFO["version"]}}
DEFAULTS = {"timeout_s": 60.0, "max_result_chars": 20000, "max_rounds": 8, "start_timeout_s": 120.0,
            "max_images": 4, "max_image_bytes": 5_000_000, "tools_refresh_s": 300.0}
# the pictures a tool result may hand the model (the vision encoder's formats); others stay a placeholder
IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")


class McpError(RuntimeError):
    """A server answered with an error, stopped, or could not be reached.  `code`: the JSON-RPC error's, if any."""

    def __init__(self, message: str, code=None, data=None):
        super().__init__(message)
        self.code, self.data = code, data


class McpSessionExpired(McpError):
    """A 2025-06-18 HTTP server answered 404 to the session: the request never ran (safe to send again)."""


class McpTimeout(McpError):
    pass


class McpCancelled(McpError):
    """The chat was stopped while the call ran."""


class _Slot:
    """One request waiting for its response."""

    def __init__(self):
        self.done = threading.Event()
        self.msg = None
        self.error = None
        self.resp = None                                 # (HTTP: the open response, closed to cancel)


def _wait(slot: _Slot, timeout: float, cancel: threading.Event | None, what: str):
    """Wait for a response, checking the chat's stop button and the deadline a few times a second."""
    deadline = time.monotonic() + timeout
    while not slot.done.wait(0.05):
        if cancel is not None and cancel.is_set():
            raise McpCancelled("stopped")
        if time.monotonic() > deadline:
            raise McpTimeout(f"{what} timed out after {timeout:g} s")
    if slot.error:
        raise slot.error
    msg = slot.msg
    if "error" in msg:
        err = msg["error"] if isinstance(msg["error"], dict) else {"message": str(msg["error"])}
        raise McpError(f"{err.get('message') or 'error'} (code {err.get('code')})", err.get("code"), err.get("data"))
    return msg.get("result") or {}


# ------------------------------------------------------------------------------------------------ transports
class StdioTransport:
    """A server Strata starts: JSON-RPC messages one per line on its stdin and stdout; its stderr is its log."""
    kind = "stdio"

    def __init__(self, name: str, cfg: dict):
        self.name, self.cfg = name, cfg
        self.proc = None
        self.lock = threading.Lock()                    # the pending requests
        self.write_lock = threading.Lock()              # stdin; separate, so a full pipe can't block the reader
        self.pending: dict[int, _Slot] = {}
        self.next_id = 0
        self.stderr = collections.deque(maxlen=40)       # its last log lines, for the error message when it fails
        self.protocol = PROTOCOL
        self.modern = False                              # 2026-07-28 (McpServer sets it after server/discover)

    def start(self):
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (self.cfg.get("env") or {}).items()})
        command = str(self.cfg["command"])
        # On Windows `npx`, `uvx` and friends are .cmd files that CreateProcess finds only with their extension
        exe = shutil.which(command, path=env.get("PATH")) or command
        extra = {}
        if os.name == "nt":
            extra["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            extra["start_new_session"] = True           # its own process group, so close() ends its children too
        try:
            self.proc = subprocess.Popen([exe, *[str(a) for a in self.cfg.get("args") or []]], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=self.cfg.get("cwd") or None,
                                         env=env, **extra)
        except OSError as e:
            raise McpError(f"could not start {command!r}: {e}") from None
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and not getattr(self, "ended", False)

    @staticmethod
    def _lines(f):
        """A pipe's lines until it closes (or close() closed it under us)."""
        try:
            yield from f
        except (OSError, ValueError):
            return

    def _read_stderr(self):
        for raw in self._lines(self.proc.stderr):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self.stderr.append(line)
                if os.environ.get("MAYA_DEBUG"):
                    print(f"[mcp {self.name}] {line}", flush=True)

    def _read(self):
        for raw in self._lines(self.proc.stdout):
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:                           # a server that prints to stdout; the spec forbids it
                self.stderr.append(line)
                continue
            for m in msg if isinstance(msg, list) else [msg]:
                if isinstance(m, dict):
                    self._dispatch(m)
        self.ended = True
        code = self.proc.poll()
        err = McpError(f"the server stopped{f' (exit code {code})' if code is not None else ''}{self._tail()}")
        with self.lock:
            slots, self.pending = list(self.pending.values()), {}
        for s in slots:
            s.error = err
            s.done.set()

    def _tail(self) -> str:
        return f": {self.stderr[-1][:300]}" if self.stderr else ""

    def _dispatch(self, m: dict):
        if "method" in m:
            if "id" in m:                                # a request from the server: we offer no client features
                try:
                    if m["method"] == "ping":
                        self._send({"jsonrpc": "2.0", "id": m["id"], "result": {}})
                    else:
                        self._send({"jsonrpc": "2.0", "id": m["id"],
                                    "error": {"code": -32601, "message": f"method not supported: {m['method']}"}})
                except McpError:
                    pass
            return                                       # notifications (log messages, list changes): not used
        with self.lock:
            slot = self.pending.pop(m.get("id"), None)
        if slot is not None:                             # an answer to a call that timed out is simply dropped
            slot.msg = m
            slot.done.set()

    def _send(self, msg: dict):
        data = json.dumps(msg, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            with self.write_lock:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except (OSError, ValueError):
            raise McpError(f"the server stopped{self._tail()}") from None

    def request(self, method: str, params: dict, timeout: float, cancel=None):
        if not self.alive():
            raise McpError(f"the server is not running{self._tail()}")
        slot = _Slot()
        with self.lock:
            self.next_id += 1
            rid = self.next_id
            self.pending[rid] = slot
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            return _wait(slot, timeout, cancel, method)
        except (McpTimeout, McpCancelled) as e:
            with self.lock:
                self.pending.pop(rid, None)
            try:                                         # tell the server to stop working on it
                self.notify("notifications/cancelled", {"requestId": rid, "reason": str(e)})
            except McpError:
                pass
            raise

    def notify(self, method: str, params: dict | None = None):
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})})

    def close(self):
        """As the spec says: close its stdin, give it a moment to exit, then end it (and what it started)."""
        p = self.proc
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._kill_tree(p)
        for f in (p.stdout, p.stderr):
            try:
                f.close()
            except OSError:
                pass

    @staticmethod
    def _kill_tree(p):
        try:
            if os.name == "nt":                          # npx.cmd -> node: end the whole tree
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10)
            else:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            p.kill()
        except OSError:
            pass


class HttpTransport:
    """A server at an address (Streamable HTTP): every message is a POST; the answer is JSON or an event stream that
    carries it.  The session id the server hands out at `initialize` rides on every later request."""
    kind = "http"

    def __init__(self, name: str, cfg: dict):
        self.name, self.url = name, str(cfg["url"])
        self.headers = {str(k): str(v) for k, v in (cfg.get("headers") or {}).items()}
        self.session = None
        self.protocol = None                             # sent as MCP-Protocol-Version once negotiated
        self.modern = False                              # 2026-07-28: no session; Mcp-Method / Mcp-Name headers
        self.next_id = 0
        self.lock = threading.Lock()
        self.broken = None

    def start(self):
        pass

    def alive(self) -> bool:
        return self.broken is None

    @staticmethod
    def _header_value(v: str) -> str:
        """2026-07-28's header values: plain printable ASCII as is, anything else as =?base64?...?="""
        v = str(v)
        if all(32 <= ord(ch) < 127 for ch in v) and not (v.startswith("=?base64?") and v.endswith("?=")):
            return v
        import base64
        return "=?base64?" + base64.b64encode(v.encode("utf-8")).decode("ascii") + "?="

    def _headers(self, msg: dict | None = None) -> dict:
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
             "User-Agent": "maya", **self.headers}
        if self.modern:                                  # (no session; the method and the tool in headers)
            h["MCP-Protocol-Version"] = MODERN
            if msg and msg.get("method"):
                h["Mcp-Method"] = self._header_value(msg["method"])
                name = (msg.get("params") or {}).get("name")
                if msg["method"] in ("tools/call", "prompts/get") and name is not None:
                    h["Mcp-Name"] = self._header_value(name)
            return h
        if self.session:
            h["Mcp-Session-Id"] = self.session
        if self.protocol:
            h["MCP-Protocol-Version"] = self.protocol
        return h

    def _post(self, msg: dict, rid, timeout: float, slot: _Slot | None):
        try:
            req = urllib.request.Request(self.url, data=json.dumps(msg, ensure_ascii=False).encode("utf-8"),
                                         headers=self._headers(msg), method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if slot is not None:
                    slot.resp = r                        # (2026-07-28: a cancel closes it - the server's signal)
                if r.headers.get("Mcp-Session-Id") and not self.modern:
                    self.session = r.headers["Mcp-Session-Id"]
                if slot is None:                         # a notification: 202, nothing to read
                    return
                ctype = r.headers.get("Content-Type", "")
                if "text/event-stream" in ctype:
                    found = self._from_events(r, rid)
                else:
                    body = r.read()
                    found = None
                    parsed = json.loads(body) if body.strip() else None
                    for m in parsed if isinstance(parsed, list) else [parsed]:
                        if isinstance(m, dict) and m.get("id") == rid and "method" not in m:
                            found = m
                if found is None:
                    raise McpError("the server's answer did not contain a response")
                slot.msg = found
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except OSError:
                pass
            if e.code == 404 and self.session and not self.modern:   # the session expired: nothing ran
                self.broken = McpSessionExpired("the server ended the session")
                if slot is None:
                    raise self.broken from None
                slot.error = self.broken
                return
            try:                                         # a JSON-RPC error in the body (2026-07-28's 400s, 404s)
                body = json.loads(detail)
                if isinstance(body, dict) and isinstance(body.get("error"), dict) and slot is not None:
                    slot.msg = body
                    return
            except ValueError:
                pass
            err = McpError(f"HTTP {e.code} {e.reason}{': ' + detail if detail else ''}")
            if slot is None:
                raise err from None
            slot.error = err
        except (OSError, ValueError, McpError) as e:
            err = e if isinstance(e, McpError) else McpError(f"could not reach {self.url}: {e}")
            if slot is None:
                raise err from None
            slot.error = err
        finally:
            if slot is not None:
                slot.done.set()

    @staticmethod
    def _from_events(r, rid):
        """Read the event stream until the event that answers `rid` (it may carry notifications first)."""
        data = []
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif not line and data:
                try:
                    m = json.loads("\n".join(data))
                except ValueError:
                    m = None
                data = []
                for x in m if isinstance(m, list) else [m]:
                    if isinstance(x, dict) and x.get("id") == rid and "method" not in x:
                        return x
        return None

    def request(self, method: str, params: dict, timeout: float, cancel=None):
        if self.broken:
            raise self.broken
        with self.lock:
            self.next_id += 1
            rid = self.next_id
        slot = _Slot()
        # the POST runs on its own thread so the stop button and the deadline are noticed while it waits
        threading.Thread(target=self._post, args=({"jsonrpc": "2.0", "id": rid, "method": method, "params": params},
                                                  rid, timeout + 5, slot), daemon=True).start()
        try:
            return _wait(slot, timeout, cancel, method)
        except (McpTimeout, McpCancelled) as e:
            if self.modern:                              # 2026-07-28 over HTTP: closing the stream is the cancel
                resp = getattr(slot, "resp", None)
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:  # noqa: BLE001 - the reader thread may be using it; best effort
                        pass
                raise
            threading.Thread(target=self._quiet_notify, args=("notifications/cancelled",
                                                              {"requestId": rid, "reason": str(e)}), daemon=True).start()
            raise

    def _quiet_notify(self, method, params):
        try:
            self.notify(method, params)
        except McpError:
            pass

    def notify(self, method: str, params: dict | None = None):
        self._post({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})},
                   None, 10, None)

    def close(self):
        if not self.session:
            return
        try:                                             # end the session on the server (it may not allow that)
            req = urllib.request.Request(self.url, headers=self._headers(), method="DELETE")
            urllib.request.urlopen(req, timeout=3).close()
        except (OSError, ValueError):
            pass


# ------------------------------------------------------------------------------------------------ one server
class McpServer:
    """One configured server: started once (and again after it stopped), with the tools it listed."""

    def __init__(self, name: str, cfg: dict, settings: dict):
        self.name, self.cfg, self.settings = name, cfg, settings
        self.kind = "http" if cfg.get("url") else "stdio"
        self.status = "idle"             # idle -> starting -> ready | failed; ready -> stopped when it ends
        self.error = None
        self.tools: list[dict] = []
        self.info: dict = {}
        self.transport = None
        self.lock = threading.Lock()
        self.last_start = 0.0
        self.legacy_only = False         # set when a 2026-07-28 start was rejected (-32022): the old way from then on
        self.active = 0                  # calls in progress (a reload waits for them before it closes the server)
        self.retired = False             # taken out by a reload: no new calls
        self.idle = threading.Condition()
        self.ttl_s = None                # the server's ttlMs for its tools/list (else settings' tools_refresh_s)
        self.listed_at = 0.0             # the last tools/list
        self.refreshing = threading.Lock()

    def start(self) -> bool:
        with self.lock:
            return self._start()

    def _start(self) -> bool:
        if self.transport is not None:
            self.transport.close()
        self.status, self.error, self.last_start = "starting", None, time.monotonic()
        t = HttpTransport(self.name, self.cfg) if self.kind == "http" else StdioTransport(self.name, self.cfg)
        self.transport = t
        timeout = float(self.settings["start_timeout_s"])
        try:
            t.start()
            disc = None if self.legacy_only else self._discover(t, timeout)
            if disc is not None:                         # 2026-07-28: stateless, nothing to set up
                t.modern = True
                t.protocol = MODERN
                info = (disc.get("_meta") or {}).get("io.modelcontextprotocol/serverInfo") or {}
            else:
                res = t.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                               "clientInfo": CLIENT_INFO}, timeout)
                t.protocol = str(res.get("protocolVersion") or PROTOCOL)
                info = res.get("serverInfo") or {}
            self.info = {k: v for k, v in info.items() if k in ("name", "title", "version")} \
                if isinstance(info, dict) else {}
            self.info["protocol"] = t.protocol
            if not t.modern:
                t.notify("notifications/initialized")
            try:
                tools = self._list_tools(t, timeout)
            except McpError as e:
                if t.modern and e.code == UNSUPPORTED_VERSION:
                    return self._fall_back(t, e)
                raise
            self.tools, self.status = tools, "ready"
            names = ", ".join(x["name"] for x in tools[:8]) + (", ..." if len(tools) > 8 else "")
            print(f"[maya] MCP server {self.name!r}: {len(tools)} tool{'s' * (len(tools) != 1)}"
                  f"{' (' + names + ')' if tools else ''}", flush=True)
            return True
        except McpError as e:
            self.status, self.error, self.tools = "failed", str(e), []
            t.close()
            print(f"[maya] MCP server {self.name!r} did not start: {e}. Its tools are left out; the chat works "
                  "without them.", flush=True)
            return False

    def _list_tools(self, t, timeout: float) -> list[dict]:
        """tools/list, every page; the server's ttlMs (if it gives one) noted for the next refresh."""
        tools, cursor, ttl = [], None, None
        for _ in range(100):                             # pages; a server that never stops paging is cut off
            try:
                page = self._request(t, "tools/list", {"cursor": cursor} if cursor else {}, timeout)
            except McpError as e:
                if "code -32601" in str(e) and not tools:   # a server without tools (prompts/resources only)
                    break
                raise
            tools += [x for x in page.get("tools") or [] if isinstance(x, dict) and x.get("name")]
            if isinstance(page.get("ttlMs"), (int, float)) and not isinstance(page.get("ttlMs"), bool):
                ttl = page["ttlMs"] / 1000
            cursor = page.get("nextCursor")
            if not cursor:
                break
        self.ttl_s, self.listed_at = (max(10.0, ttl) if ttl else None), time.monotonic()
        return tools

    def refresh_due(self) -> bool:
        every = self.ttl_s or float(self.settings["tools_refresh_s"])
        return self.status == "ready" and not self.retired and time.monotonic() - self.listed_at >= every

    def refresh_tools(self, why: str = "") -> bool:
        """tools/list again (every tools_refresh_s or the server's ttlMs; after an unknown-tool error): the list is
        swapped in only when it changed (one line in the log then).  -> changed.  Errors are left to the next call."""
        if not self.refreshing.acquire(blocking=False):  # (one at a time)
            return False
        try:
            with self.lock:
                t = self.transport
            if t is None or not t.alive() or self.status != "ready":
                return False
            try:
                tools = self._list_tools(t, float(self.settings["timeout_s"]))
            except McpError as e:
                self.listed_at = time.monotonic()        # (not again at once)
                print(f"[maya] MCP server {self.name!r}: tools/list again failed ({e})", flush=True)
                return False
            if tools == self.tools:
                return False
            old = {x["name"] for x in self.tools}
            new = {x["name"] for x in tools}
            self.tools = tools
            print(f"[maya] MCP server {self.name!r}: its tools changed{' (' + why + ')' if why else ''}: "
                  f"{len(tools)} now" + (f", added {', '.join(sorted(new - old))}" if new - old else "") +
                  (f", removed {', '.join(sorted(old - new))}" if old - new else ""), flush=True)
            return True
        finally:
            self.refreshing.release()

    @staticmethod
    def _discover(t, timeout: float) -> dict | None:
        """server/discover: its result when the server speaks 2026-07-28, None otherwise (an error - a 2025 server's
        unknown method, a rejected version, a 400 without a known error - or no answer: the old way then)."""
        t.modern = True                                  # (HTTP: the probe carries the new headers)
        try:
            # (a server that does not answer it at all is waited for a while, then started the old way)
            res = t.request("server/discover", {"_meta": modern_meta()}, min(timeout, 30.0))
        except McpTimeout:
            return None
        except McpError:
            if not t.alive():                            # (it stopped: the old way would not start it either)
                raise
            return None
        finally:
            t.modern = False
        versions = res.get("supportedVersions") if isinstance(res, dict) else None
        return res if isinstance(versions, list) and MODERN in versions else None

    @staticmethod
    def _request(t, method: str, params: dict, timeout: float, cancel=None) -> dict:
        """A request in the server's era: 2026-07-28's `_meta` on each one and its `resultType` checked."""
        if not t.modern:
            return t.request(method, params, timeout, cancel)
        res = t.request(method, {**params, "_meta": modern_meta()}, timeout, cancel)
        kind = res.get("resultType", "complete") if isinstance(res, dict) else "complete"
        if kind == "complete":
            return res
        if kind == "input_required" and method == "tools/call":   # (MRTR: Maya offers no client features)
            return {"isError": True, "content": [{"type": "text",
                                                  "text": "the tool asked for input Maya cannot provide"}]}
        raise McpError(f"{method}: an answer of an unknown kind ({kind!r})")

    def _fall_back(self, t, e: McpError) -> bool:
        """A 2026-07-28 server that rejected the version after all: started again the 2025-06-18 way."""
        print(f"[maya] MCP server {self.name!r} rejected protocol {MODERN} ({e}); using {PROTOCOL}", flush=True)
        t.close()
        self.legacy_only = True
        return self._start()

    def call(self, tool: str, arguments: dict, timeout: float, cancel=None) -> dict:
        with self.idle:
            if self.retired:
                raise McpError("the server was removed from the configuration")
            self.active += 1
        try:
            return self._call(tool, arguments, timeout, cancel)
        finally:
            with self.idle:
                self.active -= 1
                self.idle.notify_all()

    def _refresh_soon(self, why: str) -> None:
        threading.Thread(target=self.refresh_tools, args=(why,), daemon=True, name=f"mcp-list-{self.name}").start()

    def retire(self, grace: float) -> None:
        """A reload took it out: no new calls; the ones in progress get up to `grace` s to finish, then it is closed
        (a call still running then ends with an error: the server stopped).  Returns at once (a thread waits)."""
        with self.idle:
            self.retired = True

        def wait_then_close():
            end = time.monotonic() + grace
            with self.idle:
                while self.active and time.monotonic() < end:
                    self.idle.wait(max(0.0, end - time.monotonic()))
            self.close()
            self.status = "removed"
        threading.Thread(target=wait_then_close, daemon=True, name=f"mcp-retire-{self.name}").start()

    def _call(self, tool: str, arguments: dict, timeout: float, cancel=None) -> dict:
        with self.lock:
            if self.transport is None or not self.transport.alive():
                # it stopped since its last call (a crash, an expired session): start it again; one that failed to
                # start is tried again at most every 10 s, so a broken command does not run on every call
                if self.status == "failed" and time.monotonic() - self.last_start < 10:
                    raise McpError(f"the server is not running ({self.error or 'it stopped'})")
                print(f"[maya] MCP server {self.name!r} had stopped; starting it again", flush=True)
                if not self._start():
                    raise McpError(f"the server could not be started again: {self.error}")
            t = self.transport
        try:
            res = self._request(t, "tools/call", {"name": tool, "arguments": arguments}, timeout, cancel)
            if res.get("isError") and "unknown tool" in result_text(res).lower():
                self._refresh_soon("an unknown tool")
            return res
        except McpSessionExpired:
            # (2025-06-18 over HTTP: the session expired - the call never ran, so it goes once more in a new one;
            #  no other failed call is sent again)
            print(f"[maya] MCP server {self.name!r} ended the session; a new one for this call", flush=True)
            with self.lock:
                if self.transport is t and not self._start():
                    raise McpError(f"the server could not be started again: {self.error}") from None
                t = self.transport
            return self._request(t, "tools/call", {"name": tool, "arguments": arguments}, timeout, cancel)
        except McpError as e:
            if e.code == -32602 or "unknown tool" in str(e).lower():
                self._refresh_soon("an unknown tool")    # (the model gets the error now; the next turn the new list)
            if t.modern and e.code == UNSUPPORTED_VERSION:   # (the server changed its mind: the old way, then again)
                with self.lock:
                    self.legacy_only = True
                    if not self._start():
                        raise McpError(f"the server could not be started again: {self.error}") from None
                    t = self.transport
                return self._request(t, "tools/call", {"name": tool, "arguments": arguments}, timeout, cancel)
            if not t.alive():
                self.status, self.error = "stopped", str(e)
            raise

    def close(self):
        with self.lock:
            if self.transport is not None:
                self.transport.close()
            if self.status in ("ready", "starting"):
                self.status = "stopped"


# ------------------------------------------------------------------------------------------------ the hub
def _image_of(block: dict) -> tuple[str, str] | None:
    """(mime type, base64) of an image block or an embedded image resource; None for anything else."""
    if block.get("type") == "image":
        mime, data = str(block.get("mimeType") or ""), block.get("data")
    elif block.get("type") == "resource":
        res = block.get("resource") or {}
        mime, data = str(res.get("mimeType") or ""), res.get("blob")
    else:
        return None
    return (mime.lower(), data) if isinstance(data, str) and data and mime.lower().startswith("image/") else None


def result_images(result: dict, max_images: int, max_bytes: int) -> list[str]:
    """The pictures of a tool result the model is shown (data: URLs, in order): the vision encoder's formats, at most
    `max_images` of them and none over `max_bytes`; result_text names the rest."""
    out = []
    for block in result.get("content") or []:
        img = _image_of(block) if isinstance(block, dict) else None
        if img and len(out) < max_images and img[0] in IMAGE_TYPES and len(img[1]) * 3 // 4 <= max_bytes:
            out.append(f"data:{img[0]};base64,{img[1]}")
    return out


def result_text(result: dict, shown: int = 0) -> str:
    """An MCP tool result as the text the model reads: the text blocks as they are, other blocks named.  `shown`: the
    first that many images (result_images's) reach the model as pictures, named as such here."""
    parts = []
    n_img = 0
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        img = _image_of(block)
        if img and img[0] in IMAGE_TYPES and n_img < shown:
            n_img += 1
            size = len(img[1]) * 3 // 4
            parts.append(f"[image {n_img} ({img[0]}, {size:,} bytes): attached below]")
            continue
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "resource":
            res = block.get("resource") or {}
            parts.append(str(res["text"]) if "text" in res else f"[resource {res.get('uri', '')} "
                                                                  f"({res.get('mimeType', 'binary')}), not shown]")
        elif kind == "resource_link":
            parts.append(f"[resource link: {block.get('name') or ''} {block.get('uri', '')}]".replace("  ", " "))
        elif kind in ("image", "audio"):
            size = len(block.get("data") or "") * 3 // 4
            parts.append(f"[{kind} ({block.get('mimeType', '?')}, {size:,} bytes): not shown to the model]")
        else:
            parts.append(json.dumps(block, ensure_ascii=False))
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(name)) or "x"


class McpHub:
    """Every configured server, and the merged, namespaced tool list the model sees."""

    def __init__(self, servers: dict[str, dict], settings: dict | None = None):
        self.settings = {**DEFAULTS, **(settings or {})}
        self.servers = {name: McpServer(name, cfg, self.settings) for name, cfg in servers.items()}
        self.threads: list[threading.Thread] = []
        self._routes: dict[str, tuple[McpServer, str]] = {}
        self.reload_lock = threading.Lock()
        self._closed = threading.Event()
        self._refresher = None

    def start(self, wait: bool = False):
        """Start every server on its own thread (npx may download a package first: that must not delay the chat)."""
        self.threads = [threading.Thread(target=s.start, daemon=True, name=f"mcp-{s.name}")
                        for s in self.servers.values()]
        for t in self.threads:
            t.start()
        self._start_refresher()
        if wait:
            self.wait(None)

    def _start_refresher(self):
        """One thread: each ready server's tools/list again when due (tools_refresh_s, or its ttlMs)."""
        if self._refresher is not None:
            return

        def loop():
            while not self._closed.wait(1.0):
                for s in list(self.servers.values()):
                    if s.refresh_due():
                        s._refresh_soon("")
        self._refresher = threading.Thread(target=loop, daemon=True, name="mcp-refresh")
        self._refresher.start()

    def reload(self, servers: dict[str, dict], settings: dict | None = None) -> dict:
        """POST /v1/mcp/reload, SIGHUP: the configuration read again.  A new server starts, a removed one is closed
        (its calls in progress first get up to timeout_s to finish), a changed one (any field of its entry) is replaced
        by a new one started afresh, an unchanged one is left alone (its process, session and calls).  The settings
        change in place.  -> {"added", "removed", "restarted", "unchanged"} (names)."""
        with self.reload_lock:
            old = self.servers
            self.settings.update({**DEFAULTS, **(settings or {})})   # (no clear(): a call reads it meanwhile)
            new, started, out = {}, [], {"added": [], "removed": [], "restarted": [], "unchanged": []}
            for name, cfg in servers.items():
                cur = old.get(name)
                if cur is not None and cur.cfg == cfg:
                    new[name] = cur
                    out["unchanged"].append(name)
                    continue
                new[name] = McpServer(name, cfg, self.settings)
                started.append(new[name])
                out["restarted" if cur is not None else "added"].append(name)
            gone = [s for name, s in old.items() if new.get(name) is not s]
            out["removed"] = [s.name for s in gone if s.name not in new]
            self.servers = new                           # (one assignment: a request sees the old set or the new)
            self.routes()
            grace = float(self.settings["timeout_s"])
            for s in gone:
                s.retire(grace)
            threads = [threading.Thread(target=s.start, daemon=True, name=f"mcp-{s.name}") for s in started]
            for t in threads:
                t.start()
            self.threads = threads
            self._start_refresher()
            return out

    def wait(self, timeout: float | None) -> None:
        """Wait (up to `timeout` s in all) for servers that are still starting."""
        end = None if timeout is None else time.monotonic() + timeout
        for t in self.threads:
            t.join(None if end is None else max(0.0, end - time.monotonic()))

    def routes(self) -> dict[str, tuple[McpServer, str]]:
        """tool name the model sees -> (server, the tool's own name).  A server that stopped after it was ready keeps
        its tools here: a call starts it again."""
        out = {}
        # by server name, then tool name: the same tools in the same order after a restart (the prompt cache keeps
        # the prefix)
        for s in sorted(list(self.servers.values()), key=lambda x: x.name):
            if s.status not in ("ready", "stopped"):
                continue
            for t in sorted(s.tools, key=lambda x: str(x["name"])):
                name = f"{_clean(s.name)}__{_clean(t['name'])}"[:64]
                n = 2
                while name in out:                       # two names that differ only in cleaned characters
                    name = f"{name[:60]}_{n}"
                    n += 1
                out[name] = (s, t["name"])
        self._routes = out
        return out

    def template_tools(self, exclude=()) -> list[dict]:
        """The tools in the chat template's form ({name, description, parameters}); `exclude`: names the request
        brought itself (those win)."""
        out = []
        for name, (s, tool) in self.routes().items():
            if name in exclude:
                continue
            t = next((x for x in s.tools if x["name"] == tool), None)
            if t is None:                                # (its list changed meanwhile)
                continue
            schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
            out.append({"name": name, "description": str(t.get("description") or t.get("title") or ""),
                        "parameters": schema or {"type": "object", "properties": {}}})
        return out

    def openai_tools(self) -> list[dict]:
        return [{"type": "function", "function": t} for t in self.template_tools()]

    def call(self, name: str, arguments: dict, cancel: threading.Event | None = None) -> dict:
        """Run one tool -> {"ok", "text" (what the model reads, capped), "chars" (its full length), "truncated",
        "ms", "server", "tool", "images" (data: URLs the model is shown), "content" (the tool message's content: the
        text, or text and image items)}.  Errors become text starting with "error:"; only McpCancelled is raised."""
        t0 = time.monotonic()
        images: list[str] = []
        server, tool = self._routes.get(name) or self.routes().get(name, (None, name))
        out = {"server": server.name if server else None, "tool": tool}
        if server is None:
            text, ok = f"error: there is no tool named {name!r}", False
        else:
            try:
                res = server.call(tool, arguments if isinstance(arguments, dict) else {},
                                  float(self.settings["timeout_s"]), cancel)
                images = result_images(res, int(self.settings["max_images"]), int(self.settings["max_image_bytes"]))
                text, ok = result_text(res, len(images)), not res.get("isError")
                if not ok:
                    text = "error: " + (text or "the tool reported an error")
            except McpCancelled:
                raise
            except McpError as e:
                text, ok = f"error: {e}", False
        cap = int(self.settings["max_result_chars"])
        full = len(text)
        if cap > 0 and full > cap:
            text = text[:cap] + (f"\n\n[... truncated: the tool returned {full:,} characters; only the first "
                                 f"{cap:,} are shown]")
        out.update(ok=ok, text=text, chars=full, truncated=cap > 0 and full > cap,
                   ms=int((time.monotonic() - t0) * 1000), images=images)
        # what the tool message holds for the model: the text, or the text then the pictures (the chat template's
        # image items - the same path as an API request's tool-result images)
        out["content"] = [{"type": "text", "text": text}, *({"type": "image", "source": u} for u in images)] \
            if images else text
        return out

    def status(self) -> dict:
        """GET /mcp: every server, its state and its tools (for the web app)."""
        routes = self.routes()
        servers = []
        for s in list(self.servers.values()):
            names = {tool: n for n, (srv, tool) in routes.items() if srv is s}
            servers.append({"name": s.name, "transport": s.kind, "status": s.status, "error": s.error,
                            "info": s.info,
                            "tools": [{"name": names.get(t["name"], t["name"]), "tool": t["name"],
                                       "description": str(t.get("description") or "")[:300]} for t in s.tools]})
        return {"servers": servers, "tools": len(routes),
                "settings": {k: self.settings[k] for k in ("timeout_s", "max_result_chars", "max_rounds", "max_images",
                                                           "max_image_bytes")}}

    def close(self):
        self._closed.set()
        for s in self.servers.values():
            try:
                s.close()
            except Exception:  # noqa: BLE001 - closing is best effort
                pass


# ------------------------------------------------------------------------------------------------ config
def _check_server(name, cfg, where) -> dict:
    if not isinstance(cfg, dict):
        raise SystemExit(f"[maya] {where}: MCP server {name!r} must be an object with \"command\" or \"url\"")
    if cfg.get("url"):
        if cfg.get("type") == "sse":
            raise SystemExit(f"[maya] {where}: MCP server {name!r} uses the old SSE transport (\"type\": \"sse\"); "
                             "Strata speaks Streamable HTTP - most servers offer it at /mcp")
        if not isinstance(cfg.get("headers") or {}, dict):
            raise SystemExit(f"[maya] {where}: MCP server {name!r}: \"headers\" must be an object")
        return cfg
    if not isinstance(cfg.get("command"), str) or not cfg["command"].strip():
        raise SystemExit(f"[maya] {where}: MCP server {name!r} needs \"command\" (a program to start) or \"url\"")
    if not isinstance(cfg.get("args") or [], list):
        raise SystemExit(f"[maya] {where}: MCP server {name!r}: \"args\" must be a list")
    if not isinstance(cfg.get("env") or {}, dict):
        raise SystemExit(f"[maya] {where}: MCP server {name!r}: \"env\" must be an object")
    return cfg


def servers_from(block, where: str) -> dict[str, dict]:
    """{"name": {...}} with the entries checked; `"disabled": true` leaves one out."""
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise SystemExit(f"[maya] {where}: the MCP servers must be an object {{\"name\": {{...}}}}")
    return {str(n): _check_server(n, c, where) for n, c in block.items()
            if not (isinstance(c, dict) and c.get("disabled") is True)}


def settings_from(cfg: dict) -> dict:
    """The run config's optional `"mcp"` block: timeout_s, max_result_chars, max_rounds, start_timeout_s, max_images
    (pictures a tool result shows the model, 4), max_image_bytes (each, 5 MB)."""
    out = {}
    for key, value in (cfg.get("mcp") or {}).items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key in ("timeout_s", "start_timeout_s", "tools_refresh_s"):
            if not number or value <= 0:
                raise SystemExit(f"[maya] config mcp.{key}={value!r}: expected a number of seconds > 0")
            out[key] = float(value)
        elif key == "max_images" or key == "max_image_bytes":
            if not number or value != int(value) or value < 0:
                raise SystemExit(f"[maya] config mcp.{key}={value!r}: expected an integer >= 0")
            out[key] = int(value)
        elif key in ("max_result_chars", "max_rounds"):
            if not number or value != int(value) or value < 1:
                raise SystemExit(f"[maya] config mcp.{key}={value!r}: expected a positive integer")
            out[key] = int(value)
        else:
            print(f"[maya] config mcp.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def hub_from_config(cfg: dict, mcp_config_path: str | None = None) -> McpHub | None:
    """The run config's `"mcp_servers"` (or `"mcpServers"`) plus the servers in the --mcp-config file (Claude
    Desktop's format: {"mcpServers": {...}}); a name in both takes the file's entry.  None when there are none."""
    servers = config_servers(cfg, mcp_config_path)
    if not servers:
        return None
    return McpHub(servers, settings_from(cfg))


def config_servers(cfg: dict, mcp_config_path: str | None = None) -> dict[str, dict]:
    """The servers hub_from_config starts (SystemExit for a bad entry)."""
    servers = {}
    servers.update(servers_from(cfg.get("mcp_servers"), "config mcp_servers"))
    servers.update(servers_from(cfg.get("mcpServers"), "config mcpServers"))
    if mcp_config_path:
        try:
            with open(mcp_config_path, encoding="utf-8-sig") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise SystemExit(f"[maya] --mcp-config {mcp_config_path}: {e}") from None
        block = data.get("mcpServers", data.get("mcp_servers")) if isinstance(data, dict) else None
        if block is None:
            raise SystemExit(f"[maya] --mcp-config {mcp_config_path}: expected {{\"mcpServers\": {{...}}}}")
        servers.update(servers_from(block, f"--mcp-config {mcp_config_path}"))
    return servers


if __name__ == "__main__":                               # python -m serve.mcp config.json: list what a config offers
    hub = hub_from_config(json.load(open(sys.argv[1], encoding="utf-8-sig")) if len(sys.argv) > 1 else {},
                          sys.argv[2] if len(sys.argv) > 2 else None)
    if hub is None:
        sys.exit("no MCP servers configured")
    hub.start(wait=True)
    print(json.dumps(hub.status(), indent=1))
    hub.close()
