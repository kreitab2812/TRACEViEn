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
                        and (
                            task == "sentence"
                            or all(catalog[x][task] for x in (src, dst) if x in catalog)
                        )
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


class HybridPolicy(unittest.TestCase):
    @patch("vienthenic.router.hints", return_value={"matched": 1, "examples": []})
    def test_all_sentence_paths(self, _hints):
        api = ViEnThenic()
        api._backend = Mock()
        api._backend.generate.return_value = "sample"
        catalog = languages()
        codes = ["en", "vi", *catalog]
        unsupported = {k for k, v in catalog.items() if not v["sentence"]}
        for experimental in (False, True):
            counts = {"translated": 0, "review": 0, "suggestions": 0}
            for src in codes:
                for dst in codes:
                    if src == dst:
                        continue
                    api._backend.reset_mock()
                    r = api.translate("text", src, dst, zero_shot=experimental)
                    counts[r["status"]] += 1
                    if {src, dst} & unsupported:
                        self.assertEqual(
                            r["status"], "review" if experimental else "suggestions"
                        )
                        self.assertIsNone(r["output"])
                        self.assertEqual(
                            r["candidate"], "sample" if experimental else None
                        )
                        if src in unsupported:
                            self.assertIsNone(r["pivot"])
                            self.assertEqual(
                                api._backend.generate.call_count, int(experimental)
                            )
                    else:
                        self.assertEqual(r["status"], "translated")
                        self.assertEqual(r["output"], "sample")
            self.assertEqual(sum(counts.values()), 1332)
            self.assertEqual(counts["translated"], 650)

    def test_strict_opt_out(self):
        api = ViEnThenic()
        self.assertEqual(len(api.status()["dictionary_first"]), 11)
        self.assertEqual(len(api.status()["sentence_trained"]), 24)
        with self.assertRaises(ValueError):
            api.plan("vi", "giay", hybrid=False)
        with self.assertRaises(ValueError):
            api.translate("a", "giay", "vi", task="word", zero_shot=True)
        with self.assertRaises(ValueError):
            api.translate("a", "giay", "vi", zero_shot="false")

    def test_zero_shot_prefix(self):
        meta = {"visits": {"vi-giay/word": 1, "vi-ede/sentence": 1}}
        self.assertEqual(
            prompt("abc", "vi", "giay", "zero_shot", meta), "vi to giay: abc"
        )
        for dst in ("ede", "xyz"):
            with self.assertRaises(ValueError):
                prompt("abc", "vi", dst, "zero_shot", meta)


@unittest.skipUnless(installed(), "Cần git lfs pull để kiểm tra từ điển")
class HybridData(unittest.TestCase):
    def setUp(self):
        self.api = ViEnThenic()

    def test_both_directions_all_codes(self):
        from vienthenic import DB
        import sqlite3
        from contextlib import closing

        with (
            closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db,
            patch("vienthenic.runtime.load_engine") as load,
        ):
            for lang, count in languages().items():
                a, b = db.execute(
                    "SELECT source, vi FROM entry WHERE lang=? AND task=? ORDER BY length(source) DESC LIMIT 1",
                    (lang, "word" if count["word"] else "sentence"),
                ).fetchone()
                for text, src, dst in [(a, lang, "vi"), (b, "vi", lang)]:
                    with self.subTest(src=src, dst=dst):
                        r = self.api.translate(text, src, dst)
                        self.assertEqual(r["status"], "suggestions")
                        self.assertIsNone(r["output"])
                        self.assertTrue(
                            r["hints"][0]["matched"] or r["hints"][0]["examples"]
                        )
            load.assert_not_called()

    def test_longest_match(self):
        r = self.api.translate("ROOML seuc banz laail, xyz!", "giay", "en")
        h = r["hints"][0]
        self.assertEqual(h["unknown"], ["xyz"])
        self.assertEqual(h["coverage"], 0.8)
        self.assertEqual(
            h["segments"][0]["options"][0]["meaning"], "Tích tiểu thành đại"
        )
        self.assertIsNone(r["pivot"])
        self.assertEqual(r["steps"], [])
        self.assertEqual(
            self.api.translate("zzzzqqq", "giay", "en")["status"], "review"
        )
        self.assertEqual(
            self.api.translate("chủ nghĩa, xã hội", "vi", "giay")["hints"][0][
                "matched"
            ],
            0,
        )

    def test_approved_pivot_only(self):
        self.api._backend = Mock()
        self.api._backend.generate.side_effect = ["bản nháp", "approved"]
        r = self.api.translate("rooml", "giay", "en", zero_shot=True)
        self.assertEqual(r["candidate"], "bản nháp")
        self.assertEqual(r["status"], "review")
        self.assertIsNone(r["output"])
        self.assertIsNone(r["pivot"])
        self.assertEqual(self.api._backend.generate.call_count, 1)
        r = self.api.translate("rooml", "giay", "en", pivot="thu gom")
        self.assertEqual(r["output"], "approved")
        self.assertTrue(r["edited"])

    def test_zero_shot_reject(self):
        self.api._backend = Mock()
        self.api._backend.generate.side_effect = ["lặp lặp lặp", "mất số"]
        r = self.api.translate("rooml 5", "giay", "vi", zero_shot=True)
        self.assertIsNone(r["candidate"])
        self.assertIsNone(r["output"])
        self.assertTrue(r["warnings"])
        self.assertEqual(r["steps"][0]["attempts"], 2)

    def test_into_dictionary_via_vi(self):
        self.api._backend = Mock()
        self.api._backend.generate.return_value = "chủ nghĩa xã hội"
        for src in ("en", "muong"):
            r = self.api.translate("example", src, "giay")
            self.assertEqual(r["status"], "suggestions")
            self.assertEqual(r["pivot"], "chủ nghĩa xã hội")
            self.assertEqual(r["hints"][-1]["coverage"], 1.0)
            self.assertEqual(len(r["steps"]), 1)
            self.assertIsNone(r["output"])

    def test_unavailable_during_generation(self):
        self.api._backend = Mock()
        self.api._backend.generate.side_effect = Unavailable("offline")
        r = self.api.translate("nước", "vi", "muong")
        self.assertEqual(r["status"], "suggestions")
        self.assertIn("offline", r["warnings"])
