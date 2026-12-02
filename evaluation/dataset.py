"""Evaluation question schema and CSV/JSON import helpers."""

import csv
import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "question_id", "question", "document_id", "category", "expected_route",
    "relevant_page_numbers", "evaluation_reference", "evidence_refs", "split",
}
ROUTES = {"TEXT_ONLY", "VISION_REQUIRED"}
SPLITS = {"development", "validation", "test"}
CATEGORIES = {
    "factual", "abstract_introduction", "methodology", "multi_document",
    "figure_diagram", "chart_graph", "text_visual",
}


def _parse_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if value in (None, ""):
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        return [part.strip() for part in value.split(";") if part.strip()]
    return [value]


def normalize_question(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row)
    missing = REQUIRED_FIELDS - item.keys()
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}")
    for key in ("question_id", "question", "document_id", "category", "expected_route", "split"):
        item[key] = str(item[key]).strip()
    item["expected_route"] = item["expected_route"].upper()
    item["category"] = item["category"].lower()
    item["split"] = item["split"].lower()
    item["relevant_page_numbers"] = _parse_list(item["relevant_page_numbers"])
    item["evidence_refs"] = _parse_list(item["evidence_refs"])
    item["evaluation_reference"] = str(item["evaluation_reference"] or "").strip()
    synthetic = item.get("synthetic", False)
    item["synthetic"] = synthetic.strip().lower() in {"true", "1", "yes"} if isinstance(synthetic, str) else bool(synthetic)
    if not item["question_id"] or not item["question"] or not item["document_id"]:
        raise ValueError("question_id, question, and document_id must be non-empty")
    if item["expected_route"] not in ROUTES:
        raise ValueError(f"expected_route must be one of {sorted(ROUTES)}")
    if item["category"] not in CATEGORIES:
        raise ValueError(f"category must be one of {sorted(CATEGORIES)}")
    if item["split"] not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}")
    return item


def validate_dataset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = [normalize_question(row) for row in rows]
    ids = [row["question_id"] for row in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("question_id values must be unique")
    return normalized


def import_dataset(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("JSON dataset must be a list of question objects")
    elif path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
    else:
        raise ValueError("Dataset file must be .csv or .json")
    return validate_dataset(rows)


def export_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    columns = sorted(REQUIRED_FIELDS | {"synthetic"})
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key, ""), ensure_ascii=False)
                             if key in {"relevant_page_numbers", "evidence_refs"}
                             else row.get(key, "") for key in columns})
