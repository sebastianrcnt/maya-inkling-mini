"""Inkling 2's pictures on a second GPU: a resident `maya-vision` on its own card, the model's VLEND encoder as the
fallback.

The model's card (the RTX 3090) has no room to keep the image encoder (~1.6 GB with its work buffers) beside the model,
so by default the encoder starts per request in memory the engine lends it from the tail of its K / V (VLEND /
VRECLAIM, serve/server.py Vision).  With `"resident_device": "<GPU UUID>"` in the config's "vision" entry the encoder
instead runs for good on that other card (the RTX 3060 Ti), loaded and warmed once:

  - the same binary, mmproj and arguments as the VLEND encoder (the same --max-tokens cap, so the same resize and the
    same number of image tokens a picture), only CUDA_VISIBLE_DEVICES differs;
  - it runs outside the engine's FIFO: it shares no GPU with the engine, so a picture is read while another request
    decodes, and the engine never lends or takes back memory for it;
  - only small data cross that card's slow link (a PCIe Gen2 x1 riser): the picture's pixels in, its embeddings out
    (the SVE1 file is written from host memory, as before).

Health: the worker is started by a keeper thread (the server does not wait for it), checked to be on its card (the card
is listed by nvidia-smi and its used memory grew when the worker loaded - a worker that found no GPU would quietly run
on the CPU), and probed with a tiny picture while idle every `health_s`.  An encode that gets no answer within
`timeout_s`, a worker that stopped, or an ERR that is not about the picture itself marks it down: the request is read
again by the VLEND encoder, and the keeper restarts the worker with a growing back-off.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import queue
import signal
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path


class WorkerDown(Exception):
    """The resident encoder cannot answer: it stopped, hung, or its card is gone.  The request goes to the fallback."""


def _png(w: int, h: int, rgb=(128, 128, 128)) -> bytes:
    """A flat w x h RGB PNG (the health probe's picture), without Pillow."""
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


PROBE_PNG = _png(64, 64)
# ERR lines about the picture itself: the fallback would say the same, so the request fails with it at once
PICTURE_ERRORS = ("cannot read the image", "could not be preprocessed", "no image chunk")


def nvidia_smi(args: list[str], timeout: float = 20) -> str | None:
    try:
        r = subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def gpu_listed(device: str) -> bool | None:
    """Whether this container / PC sees the card (`device`: a GPU UUID or nvidia-smi index); None: nvidia-smi does not
    answer (it cannot be told)."""
    out = nvidia_smi(["--query-gpu=index,uuid", "--format=csv,noheader"])
    if out is None:
        return None
    return any(device in [x.strip() for x in line.split(",")] for line in out.splitlines())


def gpu_used_mib(device: str) -> int | None:
    out = nvidia_smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", device])
    try:
        return int(out.strip().splitlines()[0]) if out else None
    except (ValueError, IndexError):
        return None


class ResidentWorker:
    """One long-lived maya-vision process on `device`.  Its stdout is read by a thread into a queue, so every answer
    is waited for with a timeout (a hung encoder or a card that fell off the bus cannot hang a request)."""

    def __init__(self, args: list[str], env: dict, device: str, log=None):
        self.args = [a for a in args if a != "--no-warmup"]   # (warm: its buffers are allocated at the start)
        self.env = dict(env, CUDA_VISIBLE_DEVICES=device)
        self.env.pop("CUDA_DEVICE_ORDER", None)               # (a UUID names the card whatever the order)
        self.device, self.log = device, log
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.n_embd = 0

    def _read(self, proc):
        with contextlib.suppress(OSError, ValueError):     # (ValueError: kill() closed the pipe)
            for line in proc.stdout:
                self.lines.put(line)
        self.lines.put(None)

    START_TIMEOUT_S = 180.0

    def start(self, timeout: float | None = None):
        # (a process group of its own on POSIX: kill() ends whatever it started too)
        self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log or subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
                                     env=self.env, start_new_session=os.name != "nt")
        threading.Thread(target=self._read, args=(self.proc,), daemon=True, name="vision-resident-out").start()
        try:
            line = self._get(self.START_TIMEOUT_S if timeout is None else timeout)
        except WorkerDown:                               # (no READY in time: it must not stay behind)
            self.kill()
            raise
        if not line.startswith("READY"):
            self.kill()
            raise WorkerDown("did not start: " + line.strip())
        with contextlib.suppress(IndexError, ValueError):
            self.n_embd = int(line.split()[1])

    def _get(self, timeout: float) -> str:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise WorkerDown(f"no answer within {timeout:.0f} s") from None
        if line is None:
            code = self.proc.poll() if self.proc is not None else None
            raise WorkerDown(f"it stopped (exit code {code})")
        return line

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ask(self, line: str, timeout: float) -> str:
        if not self.alive():
            raise WorkerDown("it is not running")
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            raise WorkerDown("its input is closed") from None
        return self._get(timeout).strip()

    def kill(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            if p.poll() is None:
                with contextlib.suppress(OSError, ValueError):
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=10)
        except Exception:   # noqa: BLE001 - gone either way
            pass
        if os.name != "nt":                              # (what it started, in its group)
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)
        for f in (p.stdin, p.stdout):
            with contextlib.suppress(Exception):
                f.close()


class RoutedVision:
    """The server's `vision` when the config names a resident card: pictures go to the resident worker while it is
    healthy, else (and for videos) to `fallback`, the on-demand VLEND encoder.  The Service asks `healthy()` first,
    encodes with `encode()` under `lock` outside its FIFO, and on WorkerDown reads the whole request again through
    `fallback` inside the FIFO, as without a resident card.  The rest of the Service's uses (owed / settle, the GPU map's
    proc / lend) are the fallback's."""

    def __init__(self, fallback, device: str, env: dict | None = None, log=None, timeout_s: float = 30.0,
                 health_s: float = 30.0, start: bool = True):
        self.fallback = fallback
        self.device = str(device)
        self.dir: Path = fallback.dir
        self.timeout_s, self.health_s = float(timeout_s), float(health_s)
        self._env = dict(env if env is not None else os.environ)
        self._log = log
        self.worker: ResidentWorker | None = None
        self.lock = threading.RLock()           # one resident encode at a time; a request's pictures held together
        self.cache: dict[str, tuple[Path, int]] = {}
        self.state = "starting"                 # starting | ok | down | absent (the card is not visible)
        self.error: str | None = None
        self.counts = {"resident": 0, "fallback": 0, "failures": 0, "starts": 0}
        self.vram_mib: int | None = None
        self.last_ms: float | None = None
        self._backoff = 0.0
        self._next_try = 0.0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._keeper = None
        if start:
            self._keeper = threading.Thread(target=self._keep, daemon=True, name="vision-resident-keeper")
            self._keeper.start()

    # ------------------------------------------------------------------ the fallback's parts the Service reads
    @property
    def owed(self):
        return self.fallback.owed

    def settle(self):
        return self.fallback.settle()

    @property
    def proc(self):
        return self.fallback.proc

    @property
    def lend(self):
        return self.fallback.lend

    def active(self):
        return self.fallback.active()

    def encode_video(self, source):
        return self.fallback.encode_video(source)

    # ------------------------------------------------------------------ health
    def healthy(self) -> bool:
        return self.state == "ok" and self.worker is not None and self.worker.alive()

    def status(self) -> dict:
        state = "ok" if self.healthy() else ("down" if self.state == "ok" else self.state)
        return {"device": self.device, "state": state, "error": self.error,
                "vram_mib": self.vram_mib, "last_encode_ms": self.last_ms, **self.counts}

    def mark_down(self, why: str):
        """The worker failed: stop it, say so, and let the keeper start it again after the back-off."""
        with self.lock:
            if self.worker is not None:
                self.worker.kill()
                self.worker = None
            self.state, self.error = "down", why
            self.counts["failures"] += 1
            self._backoff = min(600.0, max(15.0, self._backoff * 2))
            self._next_try = time.monotonic() + self._backoff
            for f, _ in self.cache.values():
                f.unlink(missing_ok=True)
            self.cache.clear()
        print(f"[maya] images: the resident vision encoder on {self.device} failed ({why}) - pictures go through "
              f"the model's lent memory (VLEND) until it is back; next start in {self._backoff:.0f} s", flush=True)
        self._wake.set()

    def _start_worker(self):
        listed = gpu_listed(self.device)
        if listed is False:
            self.state, self.error = "absent", f"the card {self.device} is not visible here"
            return
        before = gpu_used_mib(self.device)
        w = ResidentWorker(self.fallback.args, self._env, self.device, self._log)
        self.counts["starts"] += 1
        t0 = time.monotonic()
        try:
            after = self._check_worker(w, before)
        except BaseException:                            # a timeout or a failed check: the worker is ended first
            w.kill()
            raise
        with self.lock:
            self.worker = w
            self.vram_mib = None if before is None or after is None else after - before
            self.state, self.error, self._backoff = "ok", None, 0.0
        print(f"[maya] images: the vision encoder is resident on {self.device} (started in "
              f"{time.monotonic() - t0:.1f} s, {self.vram_mib if self.vram_mib is not None else '?'} MiB there); the "
              "model lends it no memory while that card answers", flush=True)

    def _check_worker(self, w, before):
        """Start `w`, then: on its card, and a probe picture through it (WorkerDown otherwise) -> the card's used MiB
        after the start."""
        w.start()
        after = gpu_used_mib(self.device)
        # on its card? (no GPU visible to it: mtmd quietly runs the encoder on the CPU - ~10x slower)
        if before is not None and after is not None and after - before < 256:
            raise WorkerDown(f"it does not hold memory on {self.device} ({before} -> {after} MiB): not on the GPU")
        line = w.ask(f"ENC {self._probe_file()} {self.dir / 'resident-probe.sve'}", self.timeout_s)
        if not line.startswith("OK"):
            raise WorkerDown("the probe picture failed: " + line)
        return after

    def _probe_file(self) -> Path:
        p = self.dir / "resident-probe.png"
        if not p.is_file():
            p.write_bytes(PROBE_PNG)
        return p

    def probe(self) -> bool:
        """A tiny picture through the idle worker (skipped while it is busy - being busy answers for it)."""
        if not self.lock.acquire(blocking=False):
            return True
        try:
            if not self.healthy():
                return False
            try:
                line = self.worker.ask(f"ENC {self._probe_file()} {self.dir / 'resident-probe.sve'}", self.timeout_s)
            except WorkerDown as e:
                why = f"the health probe: {e}"
            else:
                if line.startswith("OK"):
                    return True
                why = "the health probe: " + line
        finally:
            self.lock.release()
        self.mark_down(why)
        return False

    def _keep(self):
        while not self._stop.is_set():
            if self.worker is None or not self.worker.alive():
                if self.state == "ok":           # (it stopped between requests)
                    self.mark_down("it stopped (exit code "
                                   f"{self.worker.proc.poll() if self.worker and self.worker.proc else '?'})")
                if time.monotonic() >= self._next_try:
                    try:
                        self._start_worker()
                    except (WorkerDown, OSError) as e:
                        self.state, self.error = "down", f"start failed: {e}"
                        self._backoff = min(600.0, max(15.0, self._backoff * 2))
                        self._next_try = time.monotonic() + self._backoff
                        print(f"[maya] images: the resident vision encoder on {self.device} did not start ({e}); "
                              f"VLEND reads the pictures; next try in {self._backoff:.0f} s", flush=True)
                    if self.state == "absent":   # (no such card: looked for again now and then)
                        self._next_try = time.monotonic() + 300.0
            else:
                self.probe()
            self._wake.wait(timeout=self.health_s)
            self._wake.clear()

    # ------------------------------------------------------------------ encoding
    def encode(self, source: str) -> tuple[Path, int]:
        """-> (embeddings file, image tokens) from the resident worker; WorkerDown when it cannot answer (the caller
        holds `lock` for the whole request so its pictures' files stay until copied)."""
        data = self.fallback.normalize(self.fallback.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None:
                if hit[0].is_file():
                    self.counts["resident"] += 1
                    return hit
                del self.cache[key]
            if not self.healthy():
                raise WorkerDown(self.error or "not running")
            img, out = self.dir / f"{key}.r.img", self.dir / f"{key}.r.sve"
            img.write_bytes(data)
            try:
                line = self.worker.ask(f"ENC {img} {out}", self.timeout_s)
            except WorkerDown as e:
                self.mark_down(str(e))
                raise
            finally:
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                msg = line[4:] if line.startswith("ERR") else line
                if any(m in msg for m in PICTURE_ERRORS):
                    raise ValueError("the image could not be read: " + msg)
                self.mark_down("ERR " + msg)
                raise WorkerDown(msg)
            parts = line.split()
            with contextlib.suppress(IndexError, ValueError):
                self.last_ms = float(parts[4])
            self.cache[key] = (out, int(parts[1]))
            self.counts["resident"] += 1
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        self._stop.set()
        self._wake.set()
        with self.lock:
            if self.worker is not None:
                self.worker.kill()
                self.worker = None
        self.fallback.close()
