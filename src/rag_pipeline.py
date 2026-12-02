"""Retrieval, model routing, and grounded answer generation."""

import os
import time
from pathlib import Path

from config import (
    TOP_K_TEXT, TOP_K_IMAGE, TOP_K_FINAL, MAX_IMAGES_PER_QUESTION,
    MAX_CONTEXT_CHARS, GROQ_TEXT_MODEL, GROQ_VISION_MODEL,
    ML_ROUTER_CONFIDENCE_THRESHOLD,
)
from routing.model_router import Route, RoutingDecision, route_query
from evaluation.ml_router import predict_route
from src.clients import generate_answer, generate_vision_answer
from src.retriever import retrieve


def answer_question(question, history=""):
    question_clean = question.strip().lower()
    if question_clean in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "how are you?"}:
        return "Hello! I am your Multimodal Research Paper Assistant. Ask me anything about your uploaded research papers.", [], {"greeting": True}

    start = time.perf_counter()
    results = retrieve(question, TOP_K_TEXT, TOP_K_IMAGE)
    retrieval_latency = time.perf_counter() - start
    text_results = [item for item in results if item.get("kind") == "text"]
    image_results = [item for item in results if item.get("kind") == "image"]
    rule_decision = route_query(
        question, text_results, image_results,
        text_model=GROQ_TEXT_MODEL, vision_model=GROQ_VISION_MODEL,
    )
    model_path = Path(__file__).resolve().parents[1] / "evaluation" / "models" / "xgboost_router.json"
    decision = rule_decision
    if model_path.exists():
        try:
            ml_route, probability = predict_route(
                question, text_results, image_results, model_path,
                threshold=ML_ROUTER_CONFIDENCE_THRESHOLD,
            )
            if ml_route is None:
                decision = RoutingDecision(
                    route=rule_decision.route,
                    confidence=rule_decision.confidence,
                    reason=(f"XGBoost confidence below {ML_ROUTER_CONFIDENCE_THRESHOLD:.2f}; "
                            f"used rule fallback. {rule_decision.reason}"),
                    selected_model=rule_decision.selected_model,
                    image_context_required=rule_decision.image_context_required,
                )
            else:
                route = Route(ml_route)
                decision = RoutingDecision(
                    route=route,
                    confidence=max(probability, 1 - probability),
                    reason=("XGBoost route prediction. This starter model was trained on synthetic "
                            "routing examples; replace it with validated paper-question data."),
                    selected_model=GROQ_VISION_MODEL if route == Route.VISION_REQUIRED else GROQ_TEXT_MODEL,
                    image_context_required=(route == Route.VISION_REQUIRED),
                )
        except Exception as error:
            decision = RoutingDecision(
                route=rule_decision.route,
                confidence=rule_decision.confidence,
                reason=f"XGBoost router unavailable ({error}); used rule fallback. {rule_decision.reason}",
                selected_model=rule_decision.selected_model,
                image_context_required=rule_decision.image_context_required,
            )

    if decision.route == Route.VISION_REQUIRED:
        # RRF can rank many text chunks above every image. Keep the shared
        # text results, but guarantee the best retrieved page images reach Qwen.
        selected = [item for item in results[:TOP_K_FINAL] if item.get("kind") != "image"]
        available_images = [
            item for item in image_results
            if (item.get("metadata", {}).get("image_path")
                and os.path.isfile(item["metadata"]["image_path"]))
        ]
        selected.extend(available_images[:MAX_IMAGES_PER_QUESTION])
    else:
        selected = results[:TOP_K_FINAL]

    context_parts, image_paths = [], []
    seen = set()
    for item in selected:
        metadata = item.get("metadata", {})
        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "?")
        kind = item.get("kind")
        document = item.get("document", "")
        unique_key = (source, page, kind, document)
        if unique_key in seen:
            continue
        seen.add(unique_key)
        if kind == "text":
            context_parts.append(f"[Source: {source}, page: {page}]\n{document}")
        elif kind == "image":
            context_parts.append(f"[Visual source: {source}, page: {page}] Original page image attached for visual analysis.")
            path = metadata.get("image_path")
            if path and path not in image_paths:
                image_paths.append(path)

    context = "\n\n".join(context_parts)[:MAX_CONTEXT_CHARS]
    if not results:
        return "I couldn't find relevant information. Upload and index a research paper first.", [], {
            "route": decision.to_dict(), "retrieval_latency_seconds": retrieval_latency,
            "generation_latency_seconds": 0.0, "total_latency_seconds": time.perf_counter() - start,
            "prompt_tokens": None, "completion_tokens": None,
            "estimated_cost_usd": None, "text_result_count": 0, "image_result_count": 0,
        }

    generation_start = time.perf_counter()
    if decision.route == Route.VISION_REQUIRED:
        generation = generate_vision_answer(
            question, context, image_paths[:MAX_IMAGES_PER_QUESTION], history
        )
    else:
        generation = generate_answer(question, context, history, model=decision.selected_model)

    diagnostics = {
        "route": decision.to_dict(),
        "retrieval_latency_seconds": retrieval_latency,
        "generation_latency_seconds": time.perf_counter() - generation_start,
        "total_latency_seconds": time.perf_counter() - start,
        "prompt_tokens": generation.prompt_tokens,
        "completion_tokens": generation.completion_tokens,
        "estimated_cost_usd": generation.estimated_cost_usd,
        "text_result_count": len(text_results),
        "image_result_count": sum(1 for item in selected if item.get("kind") == "image"),
    }
    return generation.answer, selected, diagnostics
