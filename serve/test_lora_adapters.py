"""serve/test_lora_adapters.py - the server's side of LoRA adapters (docs/SETTINGS.md "LoRA adapters"): load / unload /
list through the engine's LORA_* lines, a request's `adapters` checked and put on its GEN line as `adapters=`, a
request without them sending the line as before, and adapters loaded again into an engine that was restarted.

    python -m unittest serve.test_lora_adapters

Offline, no GPU: the engine is a scripted stand-in that answers the LORA_* lines.
"""
from __future__ import annotations

import contextlib
import types
import unittest

from serve.server import Service, StrataEngine


class FakeEngine:
    def __init__(self, lora=1):
        self.info = {"lora": lora}
        self.proc = types.SimpleNamespace(pid=100)
        self.loaded, self.lines = {}, []

    def command(self, line, expect, timeout=60.0):
        self.lines.append(line)
        parts = line.split(maxsplit=2)
        if parts[0] == "LORA_LOAD":
            if parts[1] in self.loaded:
                raise ValueError(f"an adapter named {parts[1]} is loaded (unload it first)")
            if parts[2].endswith("missing"):
                raise ValueError("cannot read " + parts[2])
            self.loaded[parts[1]] = parts[2]
            return f"LORA_OK {parts[1]} rank=16 alpha=16 sites=120 bytes=1000 hash=00000000000000ab"
        if parts[0] == "LORA_UNLOAD":
            if parts[1] not in self.loaded:
                raise ValueError(f"no adapter named {parts[1]}")
            del self.loaded[parts[1]]
            return f"LORA_OK {parts[1]} unloaded"
        raise AssertionError(line)


class Stub:
    _adapter_engine = Service._adapter_engine
    _adapters_synced = Service._adapters_synced
    adapters_list = Service.adapters_list
    adapter_load = Service.adapter_load
    adapter_unload = Service.adapter_unload
    adapters_key_of = Service.adapters_key_of

    def __init__(self, engine):
        self.engine = engine
        self.fifo = contextlib.nullcontext()


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.eng = FakeEngine()
        self.svc = Stub(self.eng)

    def test_load_list_unload(self):
        got = self.svc.adapter_load({"name": "qa", "path": "/w/adapters/qa.f32"})
        self.assertEqual(got["rank"], 16)
        self.assertEqual(self.eng.lines[-1], "LORA_LOAD qa /w/adapters/qa.f32")
        self.svc.adapter_load({"name": "style", "path": "/w/adapters/style.safetensors"})
        self.assertEqual([a["name"] for a in self.svc.adapters_list()["data"]], ["qa", "style"])
        self.svc.adapter_unload({"name": "qa"})
        self.assertEqual([a["name"] for a in self.svc.adapters_list()["data"]], ["style"])
        with self.assertRaises(ValueError):
            self.svc.adapter_unload({"name": "qa"})
        with self.assertRaises(ValueError):
            self.svc.adapter_load({"name": "bad", "path": "/w/missing"})
        self.assertNotIn("bad", self.svc.adapters)
        with self.assertRaises(ValueError):
            self.svc.adapter_load({"name": "a:b", "path": "/x"})

    def test_request_key(self):
        self.svc.adapter_load({"name": "qa", "path": "/a"})
        self.svc.adapter_load({"name": "style", "path": "/b"})
        self.assertEqual(self.svc.adapters_key_of(["style", "qa"]), "qa:1.0,style:1.0")
        self.assertEqual(self.svc.adapters_key_of([{"name": "qa", "scale": 0.5}, "style:2"]), "qa:0.5,style:2.0")
        self.assertEqual(self.svc.adapters_key_of("qa:0.25"), "qa:0.25")
        self.assertEqual(self.svc.adapters_key_of(["qa:0"]), "")   # (scale 0: the model alone)
        for bad in (["nope"], ["qa", "qa"], [{"name": "qa", "scale": "x"}], ["qa:x"], 7):
            with self.assertRaises(ValueError):
                self.svc.adapters_key_of(bad)

    def test_engine_line(self):
        for base in ({"temperature": 0}, {"temperature": 0.7, "top_p": 0.9}):
            line = StrataEngine.sampling_keys(base)
            self.assertNotIn("adapters=", line)
            self.assertEqual(line, StrataEngine.sampling_keys({**base, "_adapters_key": ""}))
            self.assertIn(" adapters=qa:0.5,style:1.0",
                          StrataEngine.sampling_keys({**base, "_adapters_key": "qa:0.5,style:1.0"}))

    def test_restarted_engine_gets_them_again(self):
        self.svc.adapter_load({"name": "qa", "path": "/a"})
        self.eng.proc = types.SimpleNamespace(pid=101)   # (started again: it has none)
        self.eng.loaded.clear()
        self.svc.adapters_key_of(["qa"])
        self.assertEqual(self.eng.loaded, {"qa": "/a"})

    def test_engine_without_lora(self):
        svc = Stub(FakeEngine(lora=0))
        with self.assertRaises(ValueError):
            svc.adapter_load({"name": "qa", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
