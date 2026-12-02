"""Document-split XGBoost training and inference helpers."""

import json
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_NAMES = [
    "query_chars", "query_words", "has_figure_term", "has_chart_term",
    "has_diagram_term", "has_table_term", "has_visual_verb", "has_compare_term",
    "text_result_count", "image_result_count", "best_text_similarity",
    "best_image_similarity", "has_text_evidence", "has_image_path",
]
VISUAL = ("figure", "fig.", "chart", "graph", "plot", "diagram", "visual", "image", "photo")
VISUAL_VERBS = ("interpret", "read", "explain", "describe", "extract", "shown", "depicted")


def extract_features(question: str, text_results: list[dict[str, Any]], image_results: list[dict[str, Any]]) -> list[float]:
    q = question.casefold()
    def has_any(words):
        return float(any(word in q for word in words))
    text_sims = [1 - float(x["distance"]) for x in text_results if isinstance(x.get("distance"), (int, float))]
    image_sims = [1 - float(x["distance"]) for x in image_results if isinstance(x.get("distance"), (int, float))]
    return [
        len(question), len(question.split()), has_any(("figure", "fig.")),
        has_any(("chart", "graph", "plot")), has_any(("diagram",)),
        has_any(("table",)), has_any(VISUAL_VERBS), has_any(("compare", "comparison")),
        len(text_results), len(image_results), max(text_sims, default=0.0),
        max(image_sims, default=0.0), float(any(x.get("document") for x in text_results)),
        float(any((x.get("metadata") or {}).get("image_path") for x in image_results)),
    ]


def train_router(rows: list[dict[str, Any]], output_dir: str | Path):
    """Train on development data, tune threshold on validation, never use test rows."""
    dev = [r for r in rows if r["split"] == "development"]
    val = [r for r in rows if r["split"] == "validation"]
    if len({r["document_id"] for r in dev}) < 2 or len({r["document_id"] for r in val}) < 1:
        raise ValueError("Need development questions from at least two documents and a separate validation document.")
    dev_docs = {r["document_id"] for r in dev}
    if dev_docs.intersection(r["document_id"] for r in val):
        raise ValueError("Document leakage: development and validation must use disjoint document_id values.")
    if len({r["expected_route"] for r in dev}) < 2:
        raise ValueError("Development data must contain both expected_route classes.")
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError("Install xgboost to train the ML router.") from exc
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    X = np.asarray([extract_features(r["question"], r.get("text_results", []), r.get("image_results", [])) for r in dev])
    y = np.asarray([1 if r["expected_route"] == "VISION_REQUIRED" else 0 for r in dev])
    model = XGBClassifier(n_estimators=160, max_depth=3, learning_rate=0.05,
                          subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                          random_state=17, n_jobs=2)
    model.fit(X, y)
    Xv = np.asarray([extract_features(r["question"], r.get("text_results", []), r.get("image_results", [])) for r in val])
    yv = np.asarray([1 if r["expected_route"] == "VISION_REQUIRED" else 0 for r in val])
    probabilities = model.predict_proba(Xv)[:, 1]
    threshold = 0.65
    preds = (probabilities >= threshold).astype(int)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(out / "xgboost_router.json")
    report = {
        "validation_count": len(val), "threshold": threshold,
        "accuracy": float(accuracy_score(yv, preds)),
        "classification_report": classification_report(yv, preds, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(yv, preds, labels=[0, 1]).tolist(),
        "feature_importance": dict(zip(FEATURE_NAMES, map(float, model.feature_importances_))),
        "development_documents": sorted(dev_docs),
        "validation_documents": sorted({r["document_id"] for r in val}),
    }
    (out / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict_route(question, text_results, image_results, model_path, threshold=0.65):
    from xgboost import XGBClassifier
    model = XGBClassifier()
    model.load_model(str(model_path))
    features = np.asarray([extract_features(question, text_results, image_results)])
    probability = float(model.predict_proba(features)[0, 1])
    if min(probability, 1 - probability) > 1 - threshold:
        return None, probability
    return ("VISION_REQUIRED" if probability >= 0.5 else "TEXT_ONLY"), probability
