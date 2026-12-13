"""Automated unit and integration tests for Rule-Based NLP Engine, Evaluation, SQLite, and Flask API."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from app import create_app
from evaluation import evaluate_engine
from nlp_engine import RuleBasedHateSpeechEngine
from sample_dataset import SAMPLE_DATASET


class TestRuleBasedHateSpeechSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = RuleBasedHateSpeechEngine()
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_hate_speech.db"
        self.app = create_app(db_path=self.db_path)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_preprocessing_pipeline(self) -> None:
        raw = "@Alice Check https://t.co/abc123!! Running & hating things is NOT good #NLP"
        prep = self.engine.preprocess(raw)
        self.assertEqual(prep.lowercased_text, raw.lower())
        self.assertNotIn("https://", prep.cleaned_text)
        self.assertNotIn("alice", prep.cleaned_text)
        self.assertIn("run", prep.stemmed_tokens)
        self.assertIn("hate", prep.stemmed_tokens)
        self.assertIn("good", prep.stemmed_tokens)
        self.assertIn("is", prep.removed_stopwords)

    def test_invalid_and_empty_inputs(self) -> None:
        for bad in ["", "   ", "https://t.co/onlyurl @user123 !!! 12345"]:
            with self.assertRaises(ValueError):
                self.engine.analyze(bad)

    def test_classifications_and_priority(self) -> None:
        hate_res = self.engine.analyze(
            "Those immigrants are vermin and parasites! Go back to your country, you idiots!"
        )
        self.assertEqual(hate_res["category"], "Hate Speech")
        self.assertTrue(hate_res["priority_triggered"])

        off_res = self.engine.analyze("You are such a pathetic idiot and a total loser, shut up!")
        self.assertEqual(off_res["category"], "Offensive Language")

        neu_res = self.engine.analyze(
            "Good morning everyone! Excited for our Python NLP workshop today #Learning"
        )
        self.assertEqual(neu_res["category"], "Neutral")

        counter_res = self.engine.analyze(
            "We must stand against hate speech and fight racism with kindness and respect."
        )
        self.assertEqual(counter_res["category"], "Neutral")

    def test_sample_dataset_and_evaluation(self) -> None:
        self.assertGreaterEqual(len(SAMPLE_DATASET), 30)
        ev = evaluate_engine(self.engine, SAMPLE_DATASET)
        self.assertEqual(ev["total_samples"], len(SAMPLE_DATASET))
        self.assertGreaterEqual(ev["accuracy"], 85.0)
        self.assertIn("Hate Speech", ev["confusion_matrix"])
        self.assertIn("Offensive Language", ev["confusion_matrix"])
        self.assertIn("Neutral", ev["confusion_matrix"])

    def test_flask_api_and_sqlite_history(self) -> None:
        # Home page renders
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

        # Invalid text returns 400
        bad_resp = self.client.post("/api/analyze", json={"text": "   "})
        self.assertEqual(bad_resp.status_code, 400)

        # Analyze valid text & check DB persistence
        ok_resp = self.client.post(
            "/api/analyze",
            json={"text": "You are a brainless moron and this service sucks!"},
        )
        self.assertEqual(ok_resp.status_code, 200)
        payload = ok_resp.get_json()
        self.assertEqual(payload["result"]["category"], "Offensive Language")
        self.assertEqual(payload["stats"]["total_analyzed"], 1)
        row_id = payload["id"]

        # Search & filter history
        hist_resp = self.client.get("/api/history?search=moron&category=Offensive%20Language")
        self.assertEqual(hist_resp.status_code, 200)
        self.assertEqual(hist_resp.get_json()["count"], 1)

        # Delete single entry
        del_resp = self.client.delete(f"/api/history/{row_id}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.get_json()["stats"]["total_analyzed"], 0)

        # Run sample dataset batch test and clear all
        batch_resp = self.client.post("/api/sample-dataset/test", json={"save_to_history": True})
        self.assertEqual(batch_resp.status_code, 200)
        self.assertEqual(batch_resp.get_json()["tested_count"], len(SAMPLE_DATASET))

        clear_resp = self.client.delete("/api/history")
        self.assertEqual(clear_resp.status_code, 200)
        self.assertEqual(clear_resp.get_json()["stats"]["total_analyzed"], 0)

        # Evaluation endpoint
        eval_resp = self.client.get("/api/evaluation")
        self.assertEqual(eval_resp.status_code, 200)
        self.assertIn("accuracy", eval_resp.get_json()["evaluation"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
