"""Flask web application for Twitter Hate-Speech Detection Using Rule-Based NLP."""

from __future__ import annotations

from pathlib import Path
from flask import Flask, jsonify, render_template, request

from database import AnalysisDatabase
from evaluation import evaluate_engine
from nlp_engine import RuleBasedHateSpeechEngine
from sample_dataset import SAMPLE_DATASET


def create_app(db_path: Path | str | None = None) -> Flask:
    """Application factory creating configured Flask app, NLP engine, and SQLite store."""
    app = Flask(__name__)
    engine = RuleBasedHateSpeechEngine()
    db = AnalysisDatabase(db_path) if db_path else AnalysisDatabase()

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/analyze", methods=["POST"])
    def analyze_text():
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        save_to_history = payload.get("save", True)

        try:
            result = engine.analyze(text)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        record_id = None
        if save_to_history:
            record_id = db.insert_analysis(result, source="manual")

        return jsonify(
            {
                "id": record_id,
                "result": result,
                "stats": db.get_stats(),
            }
        )

    @app.route("/api/preprocess", methods=["POST"])
    def preprocess_only():
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        try:
            prep = engine.preprocess(text)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(
            {
                "preprocessing": {
                    "original_text": prep.original_text,
                    "lowercased_text": prep.lowercased_text,
                    "url_removed_text": prep.url_removed_text,
                    "cleaned_text": prep.cleaned_text,
                    "raw_tokens": prep.raw_tokens,
                    "removed_stopwords": prep.removed_stopwords,
                    "filtered_tokens": prep.filtered_tokens,
                    "stemmed_tokens": prep.stemmed_tokens,
                    "preprocessed_text": prep.preprocessed_text,
                }
            }
        )

    @app.route("/api/stats", methods=["GET"])
    def get_stats():
        return jsonify({"stats": db.get_stats()})

    @app.route("/api/history", methods=["GET"])
    def get_history():
        search = request.args.get("search", "")
        category = request.args.get("category", "All")
        records = db.get_history(search=search, category=category)
        return jsonify({"history": records, "count": len(records)})

    @app.route("/api/history/<int:entry_id>", methods=["DELETE"])
    def delete_history_item(entry_id: int):
        deleted = db.delete_entry(entry_id)
        if not deleted:
            return jsonify({"error": "History entry not found."}), 404
        return jsonify({"deleted": True, "stats": db.get_stats()})

    @app.route("/api/history", methods=["DELETE"])
    def clear_history():
        removed = db.clear_history()
        return jsonify({"cleared": True, "removed_count": removed, "stats": db.get_stats()})

    @app.route("/api/sample-dataset", methods=["GET"])
    def get_sample_dataset():
        return jsonify({"samples": SAMPLE_DATASET, "total": len(SAMPLE_DATASET)})

    @app.route("/api/sample-dataset/test", methods=["POST"])
    def run_sample_dataset_test():
        payload = request.get_json(silent=True) or {}
        save_to_history = bool(payload.get("save_to_history", True))

        analyzed_items = []
        batch_results = []
        correct = 0

        for item in SAMPLE_DATASET:
            res = engine.analyze(item["text"])
            batch_results.append(res)
            is_match = res["category"] == item["label"]
            if is_match:
                correct += 1
            analyzed_items.append(
                {
                    "id": item["id"],
                    "text": item["text"],
                    "expected": item["label"],
                    "predicted": res["category"],
                    "correct": is_match,
                    "confidence": res["confidence"],
                    "scores": res["scores"],
                    "preprocessed_text": res["preprocessing"]["preprocessed_text"],
                    "reason": res["reason"],
                }
            )

        if save_to_history:
            db.insert_batch(batch_results, source="sample_batch")

        total = len(SAMPLE_DATASET)
        return jsonify(
            {
                "tested_count": total,
                "correct_count": correct,
                "accuracy": round((correct / total) * 100, 2) if total else 0.0,
                "saved_to_history": save_to_history,
                "items": analyzed_items,
                "stats": db.get_stats(),
            }
        )

    @app.route("/api/evaluation", methods=["GET"])
    def run_evaluation():
        metrics = evaluate_engine(engine, SAMPLE_DATASET)
        return jsonify({"evaluation": metrics})

    @app.route("/api/about", methods=["GET"])
    def get_about():
        return jsonify(
            {
                "title": "Implementing Twitter Hate-Speech Detection Using Rule-Based NLP",
                "dictionaries": engine.get_dictionary_summary(),
                "dataset_size": len(SAMPLE_DATASET),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
