"""SQLite persistence for reproducible experiments and cached retrieval."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "experiments.sqlite3"


def connect(path: str | Path = DB_PATH):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY, name TEXT NOT NULL,
            dataset_hash TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS results (
            experiment_id TEXT NOT NULL, question_id TEXT NOT NULL, strategy TEXT NOT NULL,
            question TEXT NOT NULL, category TEXT NOT NULL, document_id TEXT NOT NULL,
            expected_route TEXT NOT NULL, selected_route TEXT, actual_route TEXT,
            selected_model TEXT, confidence REAL, routing_reason TEXT,
            input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL,
            latency_seconds REAL, answer TEXT, evaluation_reference TEXT,
            evidence_refs TEXT, retrieved_refs TEXT, error TEXT,
            correctness REAL, completeness REAL, visual_understanding REAL,
            citation_accuracy REAL, faithfulness REAL, answer_relevance REAL,
            context_precision REAL, context_recall REAL, human_quality REAL,
            human_notes TEXT,
            PRIMARY KEY (experiment_id, question_id, strategy)
        );
        CREATE TABLE IF NOT EXISTS retrieval_cache (
            cache_key TEXT PRIMARY KEY, question TEXT NOT NULL, results_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    return db


@contextmanager
def database(path: str | Path = DB_PATH):
    db = connect(path)
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def create_experiment(name: str, dataset_hash: str, path: str | Path = DB_PATH) -> str:
    experiment_id = str(uuid.uuid4())
    with database(path) as db:
        db.execute("INSERT INTO experiments(experiment_id,name,dataset_hash) VALUES(?,?,?)",
                   (experiment_id, name, dataset_hash))
    return experiment_id


def list_experiments(path: str | Path = DB_PATH) -> list[dict[str, Any]]:
    with database(path) as db:
        return [dict(row) for row in db.execute("SELECT * FROM experiments ORDER BY created_at DESC")]


def get_results(experiment_id: str, path: str | Path = DB_PATH) -> list[dict[str, Any]]:
    with database(path) as db:
        return [dict(row) for row in db.execute(
            "SELECT * FROM results WHERE experiment_id=? ORDER BY question_id,strategy", (experiment_id,))]


def save_result(row: dict[str, Any], path: str | Path = DB_PATH) -> None:
    columns = list(row)
    values = [json.dumps(row[key], ensure_ascii=False) if key in {"evidence_refs", "retrieved_refs"} and not isinstance(row[key], str) else row[key] for key in columns]
    placeholders = ",".join("?" for _ in columns)
    with database(path) as db:
        db.execute(f"INSERT OR REPLACE INTO results ({','.join(columns)}) VALUES ({placeholders})", values)


def get_result(experiment_id: str, question_id: str, strategy: str, path: str | Path = DB_PATH):
    with database(path) as db:
        row = db.execute("SELECT * FROM results WHERE experiment_id=? AND question_id=? AND strategy=?",
                         (experiment_id, question_id, strategy)).fetchone()
        return dict(row) if row else None


def cache_get(key: str, path: str | Path = DB_PATH):
    with database(path) as db:
        row = db.execute("SELECT results_json FROM retrieval_cache WHERE cache_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None


def cache_put(key: str, question: str, results: list[dict[str, Any]], path: str | Path = DB_PATH):
    with database(path) as db:
        db.execute("INSERT OR REPLACE INTO retrieval_cache(cache_key,question,results_json) VALUES(?,?,?)",
                   (key, question, json.dumps(results, ensure_ascii=False)))


def clear_retrieval_cache(path: str | Path = DB_PATH):
    with database(path) as db:
        db.execute("DELETE FROM retrieval_cache")


def update_human_scores(experiment_id: str, question_id: str, strategy: str, scores: dict[str, Any], path: str | Path = DB_PATH):
    fields = ["correctness", "completeness", "visual_understanding", "citation_accuracy", "human_notes"]
    values = [scores.get(field) for field in fields]
    scored = [v for v in values[:4] if v is not None]
    quality = sum(scored) / len(scored) if scored else None
    with database(path) as db:
        db.execute("UPDATE results SET correctness=?, completeness=?, visual_understanding=?, citation_accuracy=?, human_quality=?, human_notes=? WHERE experiment_id=? AND question_id=? AND strategy=?",
                   (*values[:4], quality, values[4], experiment_id, question_id, strategy))


def update_auxiliary_scores(experiment_id: str, question_id: str, strategy: str, scores: dict[str, Any], path: str | Path = DB_PATH):
    with database(path) as db:
        db.execute("UPDATE results SET faithfulness=?,answer_relevance=?,context_precision=?,context_recall=? WHERE experiment_id=? AND question_id=? AND strategy=?",
                   (scores.get("faithfulness"), scores.get("answer_relevance"),
                    scores.get("context_precision"), scores.get("context_recall"),
                    experiment_id, question_id, strategy))
