"""Evaluation metrics module computing Accuracy, Precision, Recall, F1, and Confusion Matrix."""

from __future__ import annotations

from typing import Dict, List

from nlp_engine import RuleBasedHateSpeechEngine
from sample_dataset import SAMPLE_DATASET

CATEGORIES = ["Hate Speech", "Offensive Language", "Neutral"]


def evaluate_engine(
    engine: RuleBasedHateSpeechEngine,
    dataset: List[Dict[str, str]] | None = None,
) -> dict:
    """Run actual predictions over the labelled dataset and compute classification metrics."""
    records = dataset if dataset is not None else SAMPLE_DATASET

    # Initialize 3x3 confusion matrix: matrix[actual][predicted]
    matrix: Dict[str, Dict[str, int]] = {
        actual: {pred: 0 for pred in CATEGORIES} for actual in CATEGORIES
    }

    predictions: List[dict] = []
    correct_count = 0

    for item in records:
        text = item["text"]
        expected = item["label"]
        result = engine.analyze(text)
        predicted = result["category"]

        if expected in matrix and predicted in matrix[expected]:
            matrix[expected][predicted] += 1

        is_correct = predicted == expected
        if is_correct:
            correct_count += 1

        predictions.append(
            {
                "id": item.get("id", ""),
                "text": text,
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
                "confidence": result["confidence"],
                "scores": result["scores"],
                "reason": result["reason"],
            }
        )

    total = len(records)
    accuracy = round((correct_count / total) * 100, 2) if total > 0 else 0.0

    per_class: Dict[str, dict] = {}
    precision_sum = 0.0
    recall_sum = 0.0
    f1_sum = 0.0

    for cls in CATEGORIES:
        tp = matrix[cls][cls]
        fp = sum(matrix[other][cls] for other in CATEGORIES if other != cls)
        fn = sum(matrix[cls][other] for other in CATEGORIES if other != cls)
        support = sum(matrix[cls].values())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precision_sum += precision
        recall_sum += recall
        f1_sum += f1

        per_class[cls] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    num_classes = len(CATEGORIES)
    macro_precision = round((precision_sum / num_classes) * 100, 2)
    macro_recall = round((recall_sum / num_classes) * 100, 2)
    macro_f1 = round((f1_sum / num_classes) * 100, 2)

    return {
        "total_samples": total,
        "correct_predictions": correct_count,
        "incorrect_predictions": total - correct_count,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "categories": CATEGORIES,
        "confusion_matrix": matrix,
        "predictions": predictions,
        "methodology_note": (
            "These metrics are computed dynamically from actual predicted vs. expected labels "
            f"across the {total}-record labelled test dataset. Because rule-based NLP relies on "
            "curated keyword dictionaries and linguistic patterns, observed Accuracy, Precision, "
            "Recall, and F1-score depend heavily on the size, domain diversity, slang coverage, "
            "and annotation quality of the test dataset."
        ),
    }
