"""Run paired V1/V2/V3 experiments against one cached retrieval snapshot."""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from config import TOP_K_TEXT, TOP_K_IMAGE, TOP_K_FINAL, MAX_IMAGES_PER_QUESTION, MAX_CONTEXT_CHARS, GROQ_TEXT_MODEL, GROQ_VISION_MODEL
from routing.model_router import Route, route_query
from evaluation.ml_router import predict_route
from evaluation.store import cache_get, cache_put, get_result, save_result

STRATEGIES = ["V1: Always VLM", "V2: Rule-based", "V3: ML-based"]


def _cache_key(question: str) -> str:
    raw = f"{question}\0{TOP_K_TEXT}\0{TOP_K_IMAGE}\0{TOP_K_FINAL}"
    return hashlib.sha256(raw.encode()).hexdigest()


def cached_retrieval(question: str) -> list[dict[str, Any]]:
    key = _cache_key(question)
    cached = cache_get(key)
    if cached is not None:
        return cached
    from src.retriever import retrieve
    results = retrieve(question, TOP_K_TEXT, TOP_K_IMAGE)
    cache_put(key, question, results)
    return results


def _generate_text(question, context, model):
    from src.clients import generate_answer
    return generate_answer(question, context, model=model)


def _generate_vision(question, context, image_paths):
    from src.clients import generate_vision_answer
    return generate_vision_answer(question, context, image_paths)


def _evidence(results):
    selected = results[:TOP_K_FINAL]
    text, paths, refs = [], [], []
    for item in selected:
        metadata = item.get("metadata", {})
        source, page = metadata.get("source", "Unknown"), metadata.get("page", "?")
        refs.append({"kind": item.get("kind"), "source": source, "page": page, "id": item.get("id")})
        if item.get("kind") == "text":
            text.append(f"[Source: {source}, page: {page}]\n{item.get('document', '')}")
        elif item.get("kind") == "image":
            text.append(f"[Visual source: {source}, page: {page}] Original page image attached.")
            path = metadata.get("image_path")
            if path and path not in paths:
                paths.append(path)
    return selected, "\n\n".join(text)[:MAX_CONTEXT_CHARS], paths[:MAX_IMAGES_PER_QUESTION], refs


def _decision(strategy, question, text_results, image_results, model_path, threshold):
    rule = route_query(question, text_results, image_results,
                       text_model=GROQ_TEXT_MODEL, vision_model=GROQ_VISION_MODEL)
    if strategy == "V2: Rule-based":
        return rule.route.value, rule.selected_model, rule.confidence, rule.reason, 0.0
    if strategy == "V3: ML-based":
        if not Path(model_path).exists():
            raise FileNotFoundError("Train the XGBoost router before running V3.")
        started = time.perf_counter()
        ml_route, probability = predict_route(question, text_results, image_results, model_path, threshold)
        elapsed = time.perf_counter() - started
        if ml_route is None:
            return rule.route.value, rule.selected_model, max(probability, 1 - probability), \
                f"XGBoost confidence below {threshold:.2f}; fell back to rule router. {rule.reason}", elapsed
        return ml_route, GROQ_VISION_MODEL if ml_route == Route.VISION_REQUIRED.value else GROQ_TEXT_MODEL, \
            max(probability, 1 - probability), "XGBoost prediction.", elapsed
    return Route.VISION_REQUIRED.value, GROQ_VISION_MODEL, 1.0, "Always-VLM baseline.", 0.0


def run_experiment(dataset, experiment_id, strategies=None, model_path="evaluation/models/xgboost_router.json", confidence_threshold=0.65):
    strategies = strategies or STRATEGIES
    for item in dataset:
        question = item["question"]
        retrieval_started = time.perf_counter()
        results = cached_retrieval(question)
        retrieval_latency = time.perf_counter() - retrieval_started
        text_results = [x for x in results if x.get("kind") == "text"]
        image_results = [x for x in results if x.get("kind") == "image"]
        selected, context, image_paths, refs = _evidence(results)
        for strategy in strategies:
            existing = get_result(experiment_id, item["question_id"], strategy)
            if existing and not existing.get("error"):
                continue
            row = {
                "experiment_id": experiment_id, "question_id": item["question_id"],
                "strategy": strategy, "question": question, "category": item["category"],
                "document_id": item["document_id"], "expected_route": item["expected_route"],
                "evaluation_reference": item.get("evaluation_reference", ""),
                "evidence_refs": item.get("evidence_refs", []), "retrieved_refs": refs,
            }
            route = model = confidence = reason = None
            started = time.perf_counter()
            try:
                route, model, confidence, reason, route_latency = _decision(
                    strategy, question, text_results, image_results, model_path, confidence_threshold)
                if strategy == STRATEGIES[0]:
                    if image_paths:
                        generation = _generate_vision(question, context, image_paths)
                    else:
                        # GPT-OSS is never passed to the vision function; Qwen can accept text-only input.
                        generation = _generate_text(question, context, GROQ_VISION_MODEL)
                    route = Route.VISION_REQUIRED.value
                elif route == Route.VISION_REQUIRED.value:
                    generation = _generate_vision(question, context, image_paths)
                else:
                    generation = _generate_text(question, context, GROQ_TEXT_MODEL)
                row.update({
                    "selected_route": route, "actual_route": "VISION_REQUIRED" if model == GROQ_VISION_MODEL else "TEXT_ONLY",
                    "selected_model": model, "confidence": confidence, "routing_reason": reason,
                    "input_tokens": generation.prompt_tokens, "output_tokens": generation.completion_tokens,
                    "cost_usd": generation.estimated_cost_usd,
                    "latency_seconds": retrieval_latency + time.perf_counter() - started,
                    "answer": generation.answer, "error": None,
                })
            except Exception as exc:
                row.update({
                    "selected_route": route,
                    "actual_route": ("VISION_REQUIRED" if model == GROQ_VISION_MODEL else "TEXT_ONLY") if model else None,
                    "selected_model": model, "confidence": confidence,
                    "routing_reason": reason, "input_tokens": None,
                    "output_tokens": None, "cost_usd": None,
                    "latency_seconds": retrieval_latency + time.perf_counter() - started,
                    "answer": None, "error": f"{type(exc).__name__}: {exc}",
                })
            save_result(row)


def prepare_ml_rows(dataset):
    prepared = []
    for item in dataset:
        results = cached_retrieval(item["question"])
        item_copy = dict(item)
        item_copy["text_results"] = [x for x in results if x.get("kind") == "text"]
        item_copy["image_results"] = [x for x in results if x.get("kind") == "image"]
        prepared.append(item_copy)
    return prepared
