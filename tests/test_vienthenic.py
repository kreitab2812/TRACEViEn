"""Contract and data checks. No GPU, model loading or external services."""

import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vienthenic import ViEnThenic
from vienthenic.dictionary import TASKS, installed, languages, verify_database
from vienthenic.router import InvalidOutput, Unavailable
from vienthenic.runtime import gemmax_prompt, prompt


class Routing(unittest.TestCase):
    def setUp(self):
        self.api = ViEnThenic()

    def test_all_routes(self):
        catalog = languages()
        self.assertEqual(len(catalog), 35)
        codes = ["vi", "en", *catalog]
        for src in codes:
            for dst in codes:
                for task in TASKS:
                    supported = (
                        src != dst
                        and (task == "sentence" or "en" not in (src, dst))
                        and (task != "gloss" or dst == "vi")
                        and all(catalog[x][task] for x in (src, dst) if x in catalog)
                    )
                    if supported:
                        self.assertEqual(
                            self.api.plan(src, dst, task),
                            [src, dst] if "vi" in (src, dst) else [src, "vi", dst],
                        )
                    else:
                        with self.assertRaises(ValueError):
                            self.api.plan(src, dst, task)

    def test_gpu_disabled(self):
        with patch("vienthenic.runtime.load_engine") as load:
            self.assertFalse(self.api.status()["gpu_enabled"])
            with self.assertRaises(Unavailable):
                self.api.translate("hello", "en", "vi")
            self.api.close()
            load.assert_not_called()

    def test_bridge_only(self):
        bridge = Mock(return_value="xin chào")
        with patch("vienthenic.runtime.load_engine") as load:
            api = ViEnThenic(enable_gpu=True, en_vi=bridge)
            self.assertEqual(api.translate("hello", "en", "vi")["output"], "xin chào")
            bridge.assert_called_once_with("hello", "en", "vi")
            load.assert_not_called()

    def stub(self, *results):
        self.api._backend = Mock()
        self.api._backend.generate.side_effect = results
        return self.api._backend.generate

    def test_pivot(self):
        call = self.stub("nước", "nác")
        r = self.api.translate("water", "en", "muong")
        self.assertEqual(
            (r["pivot"], r["output"], r["status"]), ("nước", "nác", "translated")
        )
        self.assertEqual(call.call_args.args, ("vi", "muong", "nước", "sentence", 1))
        self.assertEqual([s["model"] for s in r["steps"]], ["GemmaX2", "ByT5-small"])

    def test_edited_pivot(self):
        call = self.stub("water")
        r = self.api.translate("nác", "muong", "en", pivot=" nước ")
        self.assertEqual(r["output"], "water")
        self.assertTrue(r["edited"])
        call.assert_called_once_with("vi", "en", "nước", "sentence", 1)

    def test_review(self):
        call = self.stub(InvalidOutput("EOS"), "nước nước nước")
        r = self.api.translate("nác", "muong", "en")
        self.assertEqual(r["status"], "review")
        self.assertIsNone(r["output"])
        self.assertEqual(call.call_count, 2)
        self.assertEqual(len(r["steps"]), 1)
        self.assertFalse(r["steps"][0]["accepted"])
        call = self.stub("hai")
        r = self.api.translate("2", "en", "ede")
        self.assertIsNone(r["pivot"])
        self.assertEqual(call.call_count, 1)
        self.assertTrue(r["warnings"])

    def test_retry(self):
        self.stub("", "nước")
        r = self.api.translate("nác", "muong", "vi", task="word")
        self.assertEqual(r["output"], "nước")
        self.assertEqual(r["steps"][0]["attempts"], 2)

    def test_invalid(self):
        for src, dst, text, pivot in [
            ("vi", "vi", "a", None),
            ("en", "vi", "a", "b"),
            ("zz", "vi", "a", None),
            ("en", "vi", " ", None),
            ("en", "vi", "a" * 1501, None),
        ]:
            with self.assertRaises(ValueError):
                self.api.translate(text, src, dst, pivot=pivot)

    def test_prompt(self):
        meta = {"visits": {"vi-muong/word": 1, "muong-vi/sentence": 1}}
        self.assertEqual(
            prompt("nước", "vi", "muong", "word", meta), "word vi to muong: nước"
        )
        self.assertEqual(
            prompt("nác", "muong", "vi", "sentence", meta), "muong to vi: nác"
        )
        self.assertEqual(
            gemmax_prompt("water", "en-vi"),
            "Translate this from English to Vietnamese:\nEnglish: water\nVietnamese:",
        )
        with self.assertRaises(ValueError):
            prompt("nước", "vi", "muong", "phrase", meta)

    def test_pointer_is_not_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db"
            path.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
            self.assertFalse(installed(path))


@unittest.skipUnless(installed(), "Cần git lfs pull để kiểm tra từ điển")
class Data(unittest.TestCase):
    def test_catalog(self):
        counts = verify_database()
        self.assertEqual(
            (len(counts), sum(counts.values()), counts["muong"]), (35, 107878, 957)
        )
        for code in counts:
            self.assertTrue(ViEnThenic().lookup(code)["items"])

    def test_lookup(self):
        lookup = ViEnThenic().lookup
        result = lookup("muong", unicodedata.normalize("NFD", " NƯỚC "), reverse=True)
        self.assertIn("nác", [x["meaning"] for x in result["items"] if x["rank"] == 0])
        self.assertEqual(lookup("muong", "' OR 1=1 --")["items"], [])
        self.assertTrue(lookup("muong")["more"])
        self.assertFalse(
            {x["id"] for x in lookup("muong")["items"]}
            & {x["id"] for x in lookup("muong", offset=15)["items"]}
        )
        with self.assertRaises(ValueError):
            lookup("muong", reverse=True, task="gloss")
