"""Metrics computed only from real logged experiment rows."""

import math
import random
import statistics
from typing import Any

LABELS = ["TEXT_ONLY", "VISION_REQUIRED"]


def routing_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [r for r in rows if r.get("selected_route") in LABELS and r.get("expected_route") in LABELS]
    matrix = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
    for row in evaluated:
        matrix[row["expected_route"]][row["selected_route"]] += 1
    tp = matrix["VISION_REQUIRED"]["VISION_REQUIRED"]
    fp = matrix["TEXT_ONLY"]["VISION_REQUIRED"]
    fn = matrix["VISION_REQUIRED"]["TEXT_ONLY"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = len(evaluated)
    correct = sum(matrix[label][label] for label in LABELS)
    unnecessary = sum(1 for r in evaluated if r["expected_route"] == "TEXT_ONLY" and r["selected_route"] == "VISION_REQUIRED")
    text_expected = sum(1 for r in evaluated if r["expected_route"] == "TEXT_ONLY")
    return {
        "n": total, "accuracy": correct / total if total else None,
        "precision_vision": precision, "recall_vision": recall, "f1_vision": f1,
        "vision_route_recall": recall,
        "unnecessary_vlm_rate": unnecessary / text_expected if text_expected else None,
        "confusion_matrix": matrix,
    }


def _bootstrap_mean_interval(values: list[float], seed: int = 13, samples: int = 1000) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(samples)]
    means.sort()
    return means[int(samples * 0.025)], means[min(samples - 1, int(samples * 0.975))]


def strategy_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    latencies = [float(r["latency_seconds"]) for r in rows if r.get("latency_seconds") is not None]
    costs = [float(r["cost_usd"]) for r in rows if r.get("cost_usd") is not None]
    quality = [float(r["human_quality"]) for r in rows if r.get("human_quality") is not None]
    def mean(key):
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return statistics.mean(vals) if vals else None
    sorted_latency = sorted(latencies)
    p95 = sorted_latency[max(0, math.ceil(.95 * len(sorted_latency)) - 1)] if latencies else None
    return {
        "n": len(rows), "vision_calls": sum(r.get("actual_route") == "VISION_REQUIRED" for r in rows),
        "text_calls": sum(r.get("actual_route") == "TEXT_ONLY" for r in rows),
        "text_handled_pct": 100 * sum(r.get("actual_route") == "TEXT_ONLY" for r in rows) / len(rows),
        "total_cost_usd": sum(costs) if costs else None,
        "average_cost_usd": statistics.mean(costs) if costs else None,
        "average_latency_seconds": statistics.mean(latencies) if latencies else None,
        "median_latency_seconds": statistics.median(latencies) if latencies else None,
        "p95_latency_seconds": p95,
        "latency_stddev_seconds": statistics.stdev(latencies) if len(latencies) > 1 else None,
        "average_human_quality": statistics.mean(quality) if quality else None,
        "quality_stddev": statistics.stdev(quality) if len(quality) > 1 else None,
        "faithfulness": mean("faithfulness"), "answer_relevance": mean("answer_relevance"),
        "context_precision": mean("context_precision"), "context_recall": mean("context_recall"),
        "citation_accuracy": mean("citation_accuracy"), "visual_understanding": mean("visual_understanding"),
        "quality_ci_95": _bootstrap_mean_interval(quality),
    }


def paired_bootstrap_difference(a: list[float], b: list[float], seed: int = 13, samples: int = 2000):
    if len(a) != len(b) or len(a) < 2:
        return None
    diffs = [x - y for x, y in zip(a, b)]
    return _bootstrap_mean_interval(diffs, seed, samples)


def paired_cost_reduction_interval(baseline: list[float], routed: list[float], seed: int = 29, samples: int = 2000):
    if len(baseline) != len(routed) or len(baseline) < 2 or sum(baseline) <= 0:
        return None
    rng = random.Random(seed)
    pairs = list(zip(baseline, routed))
    reductions = []
    for _ in range(samples):
        draw = rng.choices(pairs, k=len(pairs))
        base_total = sum(pair[0] for pair in draw)
        route_total = sum(pair[1] for pair in draw)
        if base_total:
            reductions.append(100 * (base_total - route_total) / base_total)
    reductions.sort()
    if not reductions:
        return None
    return reductions[int(samples * .025)], reductions[min(len(reductions) - 1, int(samples * .975))]
