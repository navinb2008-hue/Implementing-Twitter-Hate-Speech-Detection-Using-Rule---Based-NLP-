"""SQLite persistence layer for Twitter Hate-Speech Detection analysis history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "hate_speech.db"


class AnalysisDatabase:
    """Manages SQLite storage, search/filtering, and dashboard statistics."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_text TEXT NOT NULL,
                    preprocessed_text TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    hate_score REAL NOT NULL,
                    offensive_score REAL NOT NULL,
                    neutral_score REAL NOT NULL,
                    detected_keywords_json TEXT NOT NULL,
                    matched_patterns_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def insert_analysis(self, result: Dict[str, Any], source: str = "manual") -> int:
        """Persist a single analysis result and return its new row ID."""
        prep = result["preprocessing"]
        scores = result["scores"]
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO analysis_history (
                    original_text,
                    preprocessed_text,
                    tokens_json,
                    category,
                    confidence,
                    hate_score,
                    offensive_score,
                    neutral_score,
                    detected_keywords_json,
                    matched_patterns_json,
                    reason,
                    source,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["original_text"],
                    prep["preprocessed_text"],
                    json.dumps(prep["stemmed_tokens"]),
                    result["category"],
                    float(result["confidence"]),
                    float(scores["hate_speech"]),
                    float(scores["offensive_language"]),
                    float(scores["neutral"]),
                    json.dumps(result["detected_keywords"]),
                    json.dumps(result["matched_patterns"]),
                    result["reason"],
                    source,
                    now_str,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def insert_batch(self, results: List[Dict[str, Any]], source: str = "sample_batch") -> int:
        """Persist multiple analysis results in a single transaction."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rows = []
        for result in results:
            prep = result["preprocessing"]
            scores = result["scores"]
            rows.append(
                (
                    result["original_text"],
                    prep["preprocessed_text"],
                    json.dumps(prep["stemmed_tokens"]),
                    result["category"],
                    float(result["confidence"]),
                    float(scores["hate_speech"]),
                    float(scores["offensive_language"]),
                    float(scores["neutral"]),
                    json.dumps(result["detected_keywords"]),
                    json.dumps(result["matched_patterns"]),
                    result["reason"],
                    source,
                    now_str,
                )
            )

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO analysis_history (
                    original_text,
                    preprocessed_text,
                    tokens_json,
                    category,
                    confidence,
                    hate_score,
                    offensive_score,
                    neutral_score,
                    detected_keywords_json,
                    matched_patterns_json,
                    reason,
                    source,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "original_text": row["original_text"],
            "preprocessed_text": row["preprocessed_text"],
            "tokens": json.loads(row["tokens_json"]),
            "category": row["category"],
            "confidence": row["confidence"],
            "scores": {
                "hate_speech": row["hate_score"],
                "offensive_language": row["offensive_score"],
                "neutral": row["neutral_score"],
            },
            "detected_keywords": json.loads(row["detected_keywords_json"]),
            "matched_patterns": json.loads(row["matched_patterns_json"]),
            "reason": row["reason"],
            "source": row["source"],
            "created_at": row["created_at"],
        }

    def get_history(self, search: str = "", category: str = "All") -> List[Dict[str, Any]]:
        """Retrieve filtered analysis records ordered newest-first."""
        query = "SELECT * FROM analysis_history WHERE 1=1"
        params: List[Any] = []

        if category and category != "All":
            query += " AND category = ?"
            params.append(category)

        if search and search.strip():
            like_term = f"%{search.strip()}%"
            query += (
                " AND (original_text LIKE ? OR preprocessed_text LIKE ? "
                "OR reason LIKE ? OR detected_keywords_json LIKE ?)"
            )
            params.extend([like_term, like_term, like_term, like_term])

        query += " ORDER BY id DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def delete_entry(self, entry_id: int) -> bool:
        """Delete a single history record by ID."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM analysis_history WHERE id = ?", (entry_id,))
            conn.commit()
            return cursor.rowcount > 0

    def clear_history(self) -> int:
        """Delete all records from analysis_history and return count removed."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM analysis_history")
            conn.commit()
            return cursor.rowcount

    def get_stats(self) -> Dict[str, Any]:
        """Compute aggregate counts, percentages, and recent items for the dashboard."""
        counts = {
            "Hate Speech": 0,
            "Offensive Language": 0,
            "Neutral": 0,
        }

        with self._connect() as conn:
            agg_rows = conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM analysis_history GROUP BY category"
            ).fetchall()
            for row in agg_rows:
                if row["category"] in counts:
                    counts[row["category"]] = int(row["cnt"])

            avg_row = conn.execute(
                """
                SELECT
                    AVG(hate_score) AS avg_hate,
                    AVG(offensive_score) AS avg_off,
                    AVG(neutral_score) AS avg_neu
                FROM analysis_history
                """
            ).fetchone()

            recent_rows = conn.execute(
                "SELECT * FROM analysis_history ORDER BY id DESC LIMIT 6"
            ).fetchall()

        total = sum(counts.values())
        percentages = {
            cat: round((cnt / total) * 100, 1) if total > 0 else 0.0
            for cat, cnt in counts.items()
        }

        return {
            "total_analyzed": total,
            "counts": {
                "hate_speech": counts["Hate Speech"],
                "offensive_language": counts["Offensive Language"],
                "neutral": counts["Neutral"],
            },
            "percentages": {
                "hate_speech": percentages["Hate Speech"],
                "offensive_language": percentages["Offensive Language"],
                "neutral": percentages["Neutral"],
            },
            "average_scores": {
                "hate_speech": round(float(avg_row["avg_hate"] or 0.0), 2),
                "offensive_language": round(float(avg_row["avg_off"] or 0.0), 2),
                "neutral": round(float(avg_row["avg_neu"] or 0.0), 2),
            },
            "recent": [self._row_to_dict(r) for r in recent_rows],
        }
