"""The resident vision encoder on its own card (serve/vision_resident.py) and its VLEND fallback, through the real
HTTP Service with protocol encoders and a checking mock model - no GPU or weights.

The fake encoders write each picture's number and which encoder read it (1 = resident, 2 = fallback) into its
embeddings; the mock model checks the records it is handed and keeps who encoded them."""

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from serve import vision_resident  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, Vision, serve  # noqa: E402

# who: 1 resident, 2 fallback.  Picture numbers: 666 -> the resident stops while reading it, 777 -> it hangs,
# 888 -> ERR about the picture (both encoders), 999 -> ERR "the vision encoder failed" (resident only)
ENCODER = r'''
import os, struct, sys, time
from pathlib import Path
who = float(os.environ["FAKE_WHO"])
print("READY 4", flush=True)
for line in sys.stdin:
    parts = line.strip().split()
    if parts == ["QUIT"]:
        break
    kind, source, output = parts
    data = Path(source).read_bytes()
    number = struct.unpack("<I", data[-4:])[0] if len(data) > 12 and data[-8:-4] == b"NUM!" else 0
    if who == 1 and number == 666:
        os._exit(3)
    if who == 1 and number == 777:
        time.sleep(3600)
    if number == 888:
        print("ERR cannot read the image " + source, flush=True)
        continue
    if who == 1 and number == 999:
        print("ERR the vision encoder failed", flush=True)
        continue
    with open(output, "wb") as f:
        f.write(struct.pack("<5i", 0x31455653, 2, 2, 1, 4))
        f.write(struct.pack("<4f", float(number), who, 0., 1.) * 2)
    print("OK 2 2 1 3", flush=True)
'''


def picture(number):
    return b"\x89PNG\r\n\x1a\n" + b"NUM!" + struct.pack("<I", number)


class ResidentHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="maya-resident-test-"))
        enc = cls.tmp / "encoder.py"
        enc.write_text(ENCODER)
        class Tokenizer(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<|begin_of_image|>", "<|image|>", "<|end_of_image|>",
                                                 "<|begin_of_video|>", "<|video|>", "<|end_of_video|>"]
        cls.tok = Tokenizer()
        cls.seen = {}                      # case -> [(number, who)]
        test = cls

        class CheckingEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                m = re.search(r"CASE=([a-z0-9-]+)", test.tok.decode(ids))
                found = []
                if embeddings:
                    with open(embeddings, "rb") as f:
                        while hdr := f.read(20):
                            magic, n, _, _, width = struct.unpack("<5i", hdr)
                            assert magic == 0x31455653 and width == 4
                            row = struct.unpack("<4f", f.read(16))
                            f.read((n - 1) * 16)
                            found.append((int(row[0]), int(row[1])))
                test.seen[m.group(1) if m else "?"] = found
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        fb = Vision({"exe": sys.executable, "mmproj": "unused"}, start=False,
                    env={**os.environ, "FAKE_WHO": "2"})
        fb.args = [sys.executable, "-u", str(enc)]
        fb._start()
        cls.fallback = fb
        # nvidia-smi is not asked here: the card's presence and memory checks answer "cannot tell"
        cls.smi = mock.patch.object(vision_resident, "nvidia_smi", lambda *a, **k: None)
        cls.smi.start()
        cls.routed = vision_resident.RoutedVision(fb, "GPU-test", env={**os.environ, "FAKE_WHO": "1"},
                                                  timeout_s=2, health_s=0.2)
        cls.engine = CheckingEngine(cls.tok, "ok", max_context=262144)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/fixtures/glm_tool_images.jinja"),
                          vision=cls.routed)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.log = io.StringIO()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.svc.response_jobs.close()
        cls.routed.close()
        cls.smi.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def wait_healthy(self, timeout=20):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.routed.healthy():
                return
            time.sleep(0.05)
        self.fail(f"the resident encoder did not come up: {self.routed.status()}")

    def ask(self, case, numbers):
        parts = [{"type": "text", "text": "CASE=" + case}] + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(picture(n)).decode()}}
            for n in numbers]
        body = {"model": "m", "messages": [{"role": "user", "content": parts}], "max_tokens": 16,
                "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with contextlib.redirect_stdout(self.log):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read().decode() or "{}")

    def restart_soon(self):
        """The keeper starts the worker again without the back-off (the tests do not wait 15 s)."""
        self.routed._next_try = 0
        self.routed._wake.set()

    def test_1_resident_reads_pictures(self):
        self.wait_healthy()
        before = dict(self.routed.counts)
        st, _ = self.ask("res-a", [1, 2, 3])
        self.assertEqual(st, 200)
        self.assertEqual(self.seen["res-a"], [(1, 1), (2, 1), (3, 1)])
        self.assertEqual(self.routed.counts["fallback"], before["fallback"])
        # the cache: the same pictures again are not encoded again, still the resident's
        st, _ = self.ask("res-b", [3, 1])
        self.assertEqual(self.seen["res-b"], [(3, 1), (1, 1)])
        self.assertIsNone(self.fallback.proc.poll())   # (the fallback was never asked, still up)

    def test_2_killed_worker_falls_back_then_returns(self):
        self.wait_healthy()
        self.routed.worker.proc.kill()
        self.routed.worker.proc.wait()
        st, _ = self.ask("killed", [10, 11])
        self.assertEqual(st, 200)
        self.assertEqual(self.seen["killed"], [(10, 2), (11, 2)])
        self.restart_soon()
        self.wait_healthy()
        st, _ = self.ask("back", [12])
        self.assertEqual(self.seen["back"], [(12, 1)])

    def test_3_dies_mid_request_retried_through_fallback(self):
        self.wait_healthy()
        fails = self.routed.counts["failures"]
        st, _ = self.ask("mid", [20, 666, 21])        # 20 read by the resident, then it stops on 666
        self.assertEqual(st, 200)
        self.assertEqual(self.seen["mid"], [(20, 2), (666, 2), (21, 2)])   # the whole request again, by one encoder
        self.assertEqual(self.routed.counts["failures"], fails + 1)
        self.assertFalse(self.routed.healthy())
        self.assertEqual(list(self.routed.dir.glob("req-*.sve")), [])      # (no request file left over)

    def test_4_hung_worker_times_out(self):
        self.restart_soon()
        self.wait_healthy()
        t = time.monotonic()
        st, _ = self.ask("hang", [777])
        self.assertEqual(st, 200)
        self.assertLess(time.monotonic() - t, 10)
        self.assertEqual(self.seen["hang"], [(777, 2)])

    def test_5_encoder_error_falls_back_picture_error_does_not(self):
        self.restart_soon()
        self.wait_healthy()
        st, _ = self.ask("enc-err", [999])
        self.assertEqual(st, 200)
        self.assertEqual(self.seen["enc-err"], [(999, 2)])
        self.restart_soon()
        self.wait_healthy()
        fb = self.routed.counts["fallback"]
        st, body = self.ask("bad-picture", [888])
        self.assertEqual(st, 400, body)
        self.assertTrue(self.routed.healthy())                   # (a bad picture is not the worker's failure)
        self.assertEqual(self.routed.counts["fallback"], fb)

    def test_6_text_only_untouched(self):
        for state in ("up", "down"):
            if state == "down":
                self.routed.mark_down("test")
            else:
                self.restart_soon()
                self.wait_healthy()
            counts = dict(self.routed.counts)
            st, body = self.ask("text-" + state, [])
            self.assertEqual(st, 200)
            self.assertEqual(self.seen["text-" + state], [])
            self.assertEqual(body["choices"][0]["message"]["content"], "ok")
            self.assertEqual({k: v for k, v in self.routed.counts.items() if k != "starts"},
                             {k: v for k, v in counts.items() if k != "starts"})

    def test_7_health_reports_it(self):
        self.restart_soon()
        self.wait_healthy()
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            h = json.load(r)
        self.assertEqual(h["vision_resident"]["state"], "ok")
        self.assertEqual(h["vision_resident"]["device"], "GPU-test")


class ResidentAbsentCard(unittest.TestCase):
    def test_absent_card_never_starts(self):
        class FB:
            dir = Path(tempfile.mkdtemp(prefix="maya-resident-absent-"))
            args = [sys.executable, "-c", "raise SystemExit(9)"]

            def close(self):
                shutil.rmtree(self.dir, ignore_errors=True)
        with mock.patch.object(vision_resident, "nvidia_smi", lambda *a, **k: "0, GPU-other\n"):
            r = vision_resident.RoutedVision(FB(), "GPU-missing", timeout_s=1, health_s=0.1)
            time.sleep(0.5)
            self.assertEqual(r.status()["state"], "absent")
            self.assertEqual(r.counts["starts"], 0)
            self.assertFalse(r.healthy())
            r.close()

    def test_worker_without_gpu_memory_is_refused(self):
        """A worker whose card's used memory did not grow ran on the CPU: refused, the fallback reads pictures."""
        class FB:
            dir = Path(tempfile.mkdtemp(prefix="maya-resident-cpu-"))
            args = [sys.executable, "-u", "-c", "print('READY 4')\nimport sys\nfor l in sys.stdin: pass"]

            def close(self):
                shutil.rmtree(self.dir, ignore_errors=True)

        def smi(args, timeout=20):
            return "0, GPU-x\n" if "--query-gpu=index,uuid" in args else "100\n"
        with mock.patch.object(vision_resident, "nvidia_smi", smi), contextlib.redirect_stdout(io.StringIO()):
            r = vision_resident.RoutedVision(FB(), "GPU-x", timeout_s=1, health_s=0.1)
            end = time.monotonic() + 10
            while r.status()["error"] is None and time.monotonic() < end:
                time.sleep(0.05)
            self.assertFalse(r.healthy())
            self.assertIn("not on the GPU", r.status()["error"])
            r.close()



# a worker that starts a child and never says READY (or says it, then hangs on the probe); both write their pids
HANG = r'''
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
open(os.environ["PIDS"], "w").write(f"{os.getpid()} {child.pid}")
if os.environ.get("READY"):
    print("READY 4", flush=True)
time.sleep(3600)
'''


@unittest.skipIf(os.name == "nt", "process groups")
class WorkerLeak(unittest.TestCase):
    """A start or a probe that times out ends the worker (and what it started) before the next try."""

    def check(self, ready):
        tmp = Path(tempfile.mkdtemp(prefix="maya-resident-leak-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "hang.py").write_text(HANG)
        pids = tmp / "pids"

        class Fallback:
            args = [sys.executable, "-u", str(tmp / "hang.py")]
            dir = tmp
        routed = vision_resident.RoutedVision(Fallback(), "GPU-test", start=False, timeout_s=1,
                                              env={**os.environ, "PIDS": str(pids), "READY": "1" if ready else ""})
        with mock.patch.object(vision_resident, "nvidia_smi", lambda *a, **k: None), \
                mock.patch.object(vision_resident.ResidentWorker, "START_TIMEOUT_S", 1.0):
            with self.assertRaises(vision_resident.WorkerDown):
                routed._start_worker()
        self.assertIsNone(routed.worker)
        for pid in map(int, pids.read_text().split()):
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                try:                                     # (reaped already, or a zombie of ours)
                    if os.waitpid(pid, os.WNOHANG) != (0, 0):
                        break
                except ChildProcessError:
                    pass
                time.sleep(0.1)
            else:
                self.fail(f"process {pid} was left running")

    def test_start_timeout(self):
        self.check(ready=False)

    def test_probe_timeout(self):
        self.check(ready=True)


if __name__ == "__main__":
    unittest.main()
