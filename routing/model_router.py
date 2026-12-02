"""Lightweight, replaceable routing policy for RAG inference."""

from dataclasses import asdict, dataclass
from enum import Enum
import re
from typing import Any, Mapping, Sequence


class Route(str, Enum):
    TEXT_ONLY = "TEXT_ONLY"
    VISION_REQUIRED = "VISION_REQUIRED"


@dataclass(frozen=True)
class RoutingDecision:
    route: Route
    confidence: float
    reason: str
    selected_model: str
    image_context_required: bool

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["route"] = self.route.value
        return result


VISUAL_PATTERNS = (
    re.compile(r"\b(?:figure|fig\.?|chart|graph|plot|diagram|visual|image|photo)\b", re.I),
    re.compile(r"\b(?:shown|depicted|illustrated|pictured)\s+(?:in|on|by)\b", re.I),
    re.compile(r"\b(?:axis|axes|legend|colorbar|trendline)\b", re.I),
    re.compile(r"\b(?:what does|interpret|read|extract)\b.{0,50}\b(?:table|figure|chart|graph|diagram)\b", re.I),
)
VISUAL_TABLE_PATTERN = re.compile(
    r"\b(?:table\s*(?:\d+|[ivx]+)|"
    r"(?:interpret|read|explain|describe|extract|compare)\b.{0,45}\btable)\b", re.I
)
TEXTUAL_TABLE_PATTERN = re.compile(r"\b(?:table of contents|table\s+the\s+results|results table)\b", re.I)
TEXT_ANSWERABLE = re.compile(
    r"\b(?:abstract|summari[sz]e|method(?:ology)?|conclusion|finding|"
    r"related work|literature|contribution|definition|explain the concept|"
    r"compare (?:the )?(?:papers?|studies|textual findings))\b", re.I
)


def _field(item: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return item.get(key, default)


def route_query(
    query: str,
    text_results: Sequence[Mapping[str, Any]] = (),
    image_results: Sequence[Mapping[str, Any]] = (),
    *,
    text_model: str = "openai/gpt-oss-120b",
    vision_model: str = "qwen/qwen3.8-27b",
) -> RoutingDecision:
    """Choose vision only for explicit visual intent or ambiguous evidence needs.

    CLIP retrieval itself never triggers vision. Image relevance is taken from a
    Chroma distance when present and normalized to a bounded similarity hint.
    """
    q = query.strip()
    explicit_visual = any(pattern.search(q) for pattern in VISUAL_PATTERNS)
    table_reference = bool(VISUAL_TABLE_PATTERN.search(q)) and not TEXTUAL_TABLE_PATTERN.search(q)
    if explicit_visual or table_reference:
        return RoutingDecision(Route.VISION_REQUIRED, 0.99,
                               "The query explicitly asks about visual evidence.",
                               vision_model, True)

    text_evidence = sum(bool(_field(item, "document", "").strip()) for item in text_results)
    image_evidence = 0
    best_similarity = 0.0
    for item in image_results:
        metadata = _field(item, "metadata", {}) or {}
        path = metadata.get("image_path")
        if path:
            image_evidence += 1
        distance = _field(item, "distance")
        if isinstance(distance, (int, float)):
            best_similarity = max(best_similarity, max(0.0, min(1.0, 1.0 - float(distance))))

    if text_evidence and (TEXT_ANSWERABLE.search(q) or not image_evidence):
        reason = ("Retrieved text supports a text-answerable request." if TEXT_ANSWERABLE.search(q)
                  else "No relevant visual evidence is needed for this query.")
        return RoutingDecision(Route.TEXT_ONLY, 0.91, reason, text_model, False)

    if text_evidence:
        return RoutingDecision(Route.TEXT_ONLY, 0.68,
                               "Retrieved text is available and the query does not explicitly require visual interpretation.",
                               text_model, False)

    if image_evidence and best_similarity >= 0.45:
        return RoutingDecision(Route.VISION_REQUIRED, 0.62,
                               "Text evidence is insufficient and retrieved visual evidence is relevant.",
                               vision_model, True)

    return RoutingDecision(Route.TEXT_ONLY, 0.55,
                           "No sufficient visual evidence supports a vision request; answer from text or state the evidence gap.",
                           text_model, False)
