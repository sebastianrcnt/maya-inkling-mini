"""serve/test_lora_train.py - the server's side of the LoRA training primitives (docs/SETTINGS.md "LoRA training"):
sessions (create, status, list, delete), forward_backward packed into rows of max_len tokens - one engine line a row,
each only while no request runs or waits - optim_step, the sampler sync (export + LORA_LOAD, again only after a step),
save_for_inference, state save / load in the training directory only, and an engine without training.

    python -m unittest serve.test_lora_train

Offline, no GPU: the engine is a stand-in that answers the TRAIN_* and LORA_* lines.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class TrainEngine(MockEngine):
    def __init__(self, *a, train=1, **k):
        super().__init__(*a, **k)
        self.info = {"lora": 1, "train": train}
        self.lines, self.batches, self.step = [], [], 0
        self.hold = None

    def command(self, line, expect, timeout=60.0):
        self.lines.append(line)
        if self.hold:
            self.hold.wait(5)
        w = line.split()
        kv = dict(x.split("=", 1) for x in w[2:] if "=" in x)
        if w[0] == "TRAIN_CREATE":
            return f"TRAIN_OK {w[1]} rank={kv['rank']}"
        if w[0] == "TRAIN_FB":
            rows = [ln.split() for ln in Path(w[2]).read_text().splitlines()]
            self.batches.append(rows)
            ws = [[float(x) for x in r[1].split(",")] for r in rows]
            n = sum(len(r[0].split(",")) for r in rows)
            wsum = sum(sum(x[1:]) for x in ws)
            return (f"TRAIN_FB_OK {w[1]} loss={2.0 * wsum:.6f} weight={wsum:.6f} targets={int(wsum)} tokens={n} "
                    f"sequences={len(rows)} rows=1 T=64 s=0.01 vram_work=1 vram_ckpt=2 lent=0")
        if w[0] == "TRAIN_OPTIM":
            self.step += 1
            return f"TRAIN_OPTIM_OK {w[1]} step={self.step} grad_norm=0.5 lr={kv.get('lr', '0.0001')}"
        if w[0] == "TRAIN_EXPORT":
            Path(w[2]).write_bytes(b"\0" * 8)
            return f"TRAIN_EXPORTED {w[2]} values=2 step={self.step}"
        if w[0] in ("TRAIN_SAVE_STATE", "TRAIN_LOAD_STATE"):
            if w[0] == "TRAIN_SAVE_STATE":
                Path(w[2]).write_bytes(b"s")
            elif not Path(w[2]).exists():
                return "ERR cannot read"
            return f"TRAIN_STATE_OK {w[1]} step={self.step} values=2"
        if w[0] == "TRAIN_DELETE":
            return f"TRAIN_DELETED {w[1]}"
        if w[0] == "LORA_LOAD":
            return f"LORA_OK {w[1]} rank=16 alpha=16 sites=120 bytes=8 hash={len(self.lines)}"
        if w[0] == "LORA_UNLOAD":
            return f"LORA_OK {w[1]} unloaded"
        raise AssertionError(line)


class TrainApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["MAYA_TRAIN_DIR"] = self.tmp.name
        tok = Tok()
        self.eng = TrainEngine(tok, "</think>8", max_context=32768)
        self.svc = Service(self.eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        os.environ.pop("MAYA_TRAIN_DIR", None)
        self.tmp.cleanup()

    def call(self, path, body=None):
        r = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=30) as x:
                return x.status, json.loads(x.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def kinds(self):
        return [ln.split()[0] for ln in self.eng.lines]

    def test_load_state_at_the_same_step_exports_the_sampler_again(self):
        self.call("/v1/train/create", {"name": "qa", "rank": 8, "max_len": 64})
        self.call("/v1/train/qa/forward_backward", {"data": [{"tokens": [1, 2, 3], "weights": [0, 1, 1]}]})
        self.call("/v1/train/qa/optim_step", {"lr": 1e-3})
        self.call("/v1/train/qa/save_state", {"file": "a"})
        self.call("/v1/train/qa/sampler", {})
        self.assertEqual(self.call("/v1/train/qa/load_state", {"file": "a"})[1]["step"], 1)   # (the same step)
        n = len(self.eng.lines)
        self.call("/v1/train/qa/sampler", {})
        self.assertEqual(self.kinds()[n:], ["TRAIN_EXPORT", "LORA_UNLOAD", "LORA_LOAD"])

    def test_loop(self):
        st, js = self.call("/v1/train/create", {"name": "qa", "rank": 8, "max_len": 64, "init": "svd", "train_a": False})
        self.assertEqual(st, 200, js)
        self.assertIn("rank=8", self.eng.lines[0])
        self.assertIn("init=svd", self.eng.lines[0])
        self.assertIn("train_a=0", self.eng.lines[0])
        data = [{"tokens": [1, 2, 3, 4], "weights": [0, 0, 1, 1]}, {"prompt_ids": [5] * 30, "completion_ids": [6] * 30},
                {"messages": [{"role": "user", "content": "what is 3 + 5?"}, {"role": "assistant", "content": "8"}]},
                {"prompt": "hi", "completion": "hello"}]
        st, fb = self.call("/v1/train/qa/forward_backward", {"data": data})
        self.assertEqual(st, 200, fb)
        # packed: every row within max_len, every datum once
        rows = self.eng.batches
        self.assertEqual(fb["rows"], len(rows))
        for r in rows:
            self.assertLessEqual(sum(len(x[0].split(",")) for x in r), 64)
        self.assertEqual(sum(len(r) for r in rows), 4)
        self.assertLess(len(rows), 4)   # (short ones share a row)
        self.assertIn(["1,2,3,4", "0.0,0.0,1.0,1.0"], [x for r in rows for x in r])
        self.assertAlmostEqual(fb["mean_loss"], 2.0)
        st, op = self.call("/v1/train/qa/optim_step", {"lr": 1e-3, "weight_decay": 0.01, "grad_clip": 1.0})
        self.assertEqual((st, op["step"]), (200, 1))
        self.assertIn("lr=0.001", self.eng.lines[-1])
        self.assertIn("wd=0.01", self.eng.lines[-1])
        st, sm = self.call("/v1/train/qa/sampler", {})
        self.assertEqual((st, sm["adapter"]), (200, "qa-sampler"))
        n = len(self.eng.lines)
        self.call("/v1/train/qa/sampler", {})                # no step since: nothing re-exported
        self.assertEqual(len(self.eng.lines), n)
        self.call("/v1/train/qa/forward_backward", {"data": data[:1]})
        self.call("/v1/train/qa/optim_step", {"lr": 1e-3})
        self.call("/v1/train/qa/sampler", {})
        self.assertEqual(self.kinds()[-3:], ["TRAIN_EXPORT", "LORA_UNLOAD", "LORA_LOAD"])
        st, js = self.call("/v1/adapters")
        self.assertEqual([a["name"] for a in js["data"]], ["qa-sampler"])
        st, sv = self.call("/v1/train/qa/save_for_inference", {"file": "qa-final", "load": True, "adapter": "qa"})
        self.assertEqual(st, 200, sv)
        self.assertEqual(Path(sv["path"]).parent, Path(self.tmp.name))
        st, ss = self.call("/v1/train/qa/save_state", {"file": "ck"})
        self.assertEqual(st, 200)
        st, ls = self.call("/v1/train/qa/load_state", {"file": "ck"})
        self.assertEqual((st, ls["step"]), (200, 2))
        st, js = self.call("/v1/train/qa")
        self.assertEqual((js["step"], js["rank"]), (2, 8))
        st, js = self.call("/v1/train")
        self.assertEqual([s["name"] for s in js["data"]], ["qa"])
        st, js = self.call("/v1/train/qa/delete", {})
        self.assertEqual(st, 200)
        self.assertEqual(self.call("/v1/train/qa")[0], 404)
        st, js = self.call("/v1/adapters")
        self.assertEqual([a["name"] for a in js["data"]], ["qa"])   # (the sampler's dropped, the saved one stays)

    def test_primitives_wait_for_requests(self):
        self.call("/v1/train/create", {"name": "w"})
        self.svc.fifo.acquire()            # a request holds the engine
        out = {}
        th = threading.Thread(target=lambda: out.update(r=self.call("/v1/train/w/forward_backward",
                                                                    {"data": [{"tokens": [1, 2], "weights": [0, 1]}]})))
        th.start()
        time.sleep(0.4)
        self.assertNotIn("TRAIN_FB", self.kinds())
        self.svc.fifo.release()
        th.join(10)
        self.assertEqual(out["r"][0], 200)

    def test_client(self):
        import sys
        sys.path.insert(0, str(ROOT / "tools"))
        from ik2_train_client import Client, TrainError
        c = Client(self.base)
        s = c.create("cl", rank=4, max_len=128)
        fb = s.forward_backward([{"tokens": [1, 2, 3], "weights": [0, 1, 1]}])
        self.assertEqual(fb["weight"], 2.0)
        self.assertEqual(s.optim_step(lr=1e-3)["step"], 1)
        self.assertEqual(s.sampler(), "cl-sampler")
        self.assertEqual(s.status()["step"], 1)
        self.assertEqual([x["name"] for x in c.sessions()], ["cl"])
        s.delete()
        with self.assertRaises(TrainError):
            c.session("cl")

    def test_refusals(self):
        st, _ = self.call("/v1/train/create", {"name": "a:b"})
        self.assertEqual(st, 400)
        st, _ = self.call("/v1/train/create", {"name": "x", "init": "pca"})
        self.assertEqual(st, 400)
        self.call("/v1/train/create", {"name": "x", "max_len": 64})
        st, _ = self.call("/v1/train/create", {"name": "x"})
        self.assertEqual(st, 400)                                     # (exists)
        st, _ = self.call("/v1/train/x/forward_backward", {"data": []})
        self.assertEqual(st, 400)
        st, _ = self.call("/v1/train/x/forward_backward", {"data": [{"tokens": [1] * 65}]})
        self.assertEqual(st, 400)                                     # (longer than max_len)
        st, _ = self.call("/v1/train/x/forward_backward", {"data": [{"tokens": [1, 2], "weights": [1]}]})
        self.assertEqual(st, 400)
        st, _ = self.call("/v1/train/x/save_state", {"file": "../escape"})
        self.assertEqual(st, 400)
        st, _ = self.call("/v1/train/x/load_state", {"file": "/etc/passwd"})
        self.assertEqual(st, 400)
        st, _ = self.call("/v1/train/nope")
        self.assertEqual(st, 404)
        st, _ = self.call("/v1/train/x/nonsense", {})
        self.assertEqual(st, 404)
        self.eng.info["train"] = 0
        st, _ = self.call("/v1/train/create", {"name": "y"})
        self.assertEqual(st, 400)


if __name__ == "__main__":
    unittest.main()
