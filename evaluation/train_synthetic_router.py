"""Build and train a visibly synthetic starter XGBoost routing model.

This demonstrates the training/runtime interface only. Replace this data with
human-labeled, document-separated research-paper questions for real evaluation.
"""

import json
from pathlib import Path

from evaluation.ml_router import train_router

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "synthetic_router_training.json"
MODEL_DIR = ROOT / "models"

TOPICS = [
    "attention mechanisms", "neural translation", "image recognition",
    "retrieval methods", "language models", "training experiments",
    "encoder decoder models", "scientific document analysis",
]

TEXT_TEMPLATES = [
    ("abstract_introduction", "Summarize the paper's abstract about {topic}.", "TEXT_ONLY"),
    ("methodology", "Explain the methodology used for {topic}.", "TEXT_ONLY"),
    ("factual", "What does the paper say about {topic} in its conclusions?", "TEXT_ONLY"),
    ("multi_document", "Compare the papers' written findings about {topic}.", "TEXT_ONLY"),
    ("abstract_introduction", "What motivation does the introduction give for {topic}?", "TEXT_ONLY"),
    ("methodology", "Describe the training procedure for {topic} from the text.", "TEXT_ONLY"),
    ("factual", "Define the term {topic} as used by the authors.", "TEXT_ONLY"),
    ("text_visual", "What written evidence supports the claim about {topic}?", "TEXT_ONLY"),
]
VISION_TEMPLATES = [
    ("figure_diagram", "Explain Figure {n}, the diagram of {topic}.", "VISION_REQUIRED"),
    ("chart_graph", "Interpret the graph showing {topic}.", "VISION_REQUIRED"),
    ("figure_diagram", "What does the architecture diagram for {topic} show?", "VISION_REQUIRED"),
    ("chart_graph", "Read the plotted trend for {topic}.", "VISION_REQUIRED"),
    ("text_visual", "Compare Figure {n} and Figure {m} about {topic}.", "VISION_REQUIRED"),
    ("figure_diagram", "Describe the visual layout of the {topic} figure.", "VISION_REQUIRED"),
    ("chart_graph", "Which curve is highest in the {topic} chart?", "VISION_REQUIRED"),
    ("text_visual", "Explain how the diagram for {topic} relates to the method.", "VISION_REQUIRED"),
]


def build_rows():
    rows = []
    split_documents = {
        "development": ["synthetic_dev_a", "synthetic_dev_b"],
        "validation": ["synthetic_validation"],
        "test": ["synthetic_test"],
    }
    for split, document_ids in split_documents.items():
        for document_index, document_id in enumerate(document_ids):
            # Keep both route classes represented in every synthetic shard.
            for route_templates in (TEXT_TEMPLATES, VISION_TEMPLATES):
                for index in range(20):
                    category, template, expected_route = route_templates[index % len(route_templates)]
                    topic = TOPICS[(index + document_index * 3) % len(TOPICS)]
                    question = template.format(
                        topic=topic, n=(index % 4) + 1, m=((index + 1) % 4) + 1
                    )
                    if expected_route == "VISION_REQUIRED":
                        text_results = [{"document": f"Synthetic text about {topic}", "distance": 0.18}]
                        image_results = [{
                            "document": f"Synthetic page image about {topic}",
                            "distance": 0.12 + (index % 5) * 0.04,
                            "metadata": {"image_path": f"synthetic/{document_id}/page-{index + 1}.jpg"},
                        }]
                    else:
                        text_results = [{"document": f"Synthetic text evidence about {topic}", "distance": 0.1}]
                        # Some text requests have irrelevant image candidates; these must not
                        # teach the classifier that an image result alone requires vision.
                        image_results = ([{
                            "document": "Irrelevant synthetic page image",
                            "distance": 0.88,
                            "metadata": {"image_path": f"synthetic/{document_id}/irrelevant.jpg"},
                        }] if index % 3 == 0 else [])
                    rows.append({
                        "question_id": f"syn-{split}-{document_index}-{expected_route}-{index:02d}",
                        "question": question,
                        "document_id": document_id,
                        "category": category,
                        "expected_route": expected_route,
                        "relevant_page_numbers": [(index % 12) + 1],
                        "evaluation_reference": "Synthetic routing label for software demonstration; not a grounded answer.",
                        "evidence_refs": [],
                        "split": split,
                        "synthetic": True,
                        "text_results": text_results,
                        "image_results": image_results,
                    })
    return rows


def main():
    rows = build_rows()
    DATA_PATH.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    report = train_router(rows, MODEL_DIR)
    report["dataset_notice"] = (
        "Synthetic policy-demonstration data only. Validation metrics are not real-paper performance. "
        "The held-out synthetic test split was not used during training or threshold selection."
    )
    (MODEL_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "model_path": str(MODEL_DIR / "xgboost_router.json"),
        "synthetic_rows": len(rows),
        "validation_count": report["validation_count"],
        "validation_accuracy_synthetic_only": report["accuracy"],
        "dataset_notice": report["dataset_notice"],
    }, indent=2))


if __name__ == "__main__":
    main()
