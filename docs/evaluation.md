# Experimental Evaluation

The app's **Routing Metrics** page is a static illustration for a 100-question workload. The optional evaluation backend modules can support later measured experiments, but the page does not run experiments or load live results.

The illustration compares:

- **V1: Always VLM** calls Groq Qwen for every question. It attaches retrieved page images when available.
- **V2: Rule-based** applies `routing/model_router.py` to choose GPT-OSS or Qwen.
- **V3: ML-based** uses the trained XGBoost model. When prediction confidence is below the configured threshold, it falls back to V2.

The shown route counts and per-call costs are fixed example assumptions, not measured data or Groq price quotes. No answer-quality or routing-accuracy claims are displayed. A starter XGBoost classifier is trained on marked synthetic routing examples, but a valid research benchmark still requires human-checked questions, evidence references, expected routes, and document-separated splits.

## Question dataset format

Import CSV or JSON. Required fields:

| Field | Meaning |
| --- | --- |
| `question_id` | Stable unique ID, shared across experiments |
| `question` | Evaluation prompt |
| `document_id` | Stable PDF/document identifier |
| `category` | `factual`, `abstract_introduction`, `methodology`, `multi_document`, `figure_diagram`, `chart_graph`, or `text_visual` |
| `expected_route` | `TEXT_ONLY` or `VISION_REQUIRED` |
| `relevant_page_numbers` | List of relevant pages |
| `evaluation_reference` | Ground-truth answer or explicit judging criteria |
| `evidence_refs` | Source/page/chunk references that support the answer |
| `split` | `development`, `validation`, or held-out `test` |
| `synthetic` | Optional Boolean; mark generated questions until a human validates them |

The evaluation dataset helper supports CSV/JSON import/export. Build a balanced set of roughly 200–300 validated questions across the requested categories. Use document IDs to keep development, validation, and test sets disjoint; do not put questions from one paper in multiple splits.

## Train the ML router

Add labeled development and validation questions from different documents. The feature builder uses query terms, query length, text/image result counts, Chroma text/image distance-derived similarity, and evidence availability. Training reads only the development split; validation is used for a held-out report. The test split is excluded. The trained model and validation feature importance/report are saved under `evaluation/models/`.

The static Streamlit page does not train the model. Run the backend from Python after installing XGBoost:

```python
import json
from evaluation.dataset import validate_dataset
from evaluation.runner import prepare_ml_rows
from evaluation.ml_router import train_router

dataset = validate_dataset(json.load(open("evaluation/dataset.json", encoding="utf-8")))
report = train_router(prepare_ml_rows(dataset), "evaluation/models")
print(report)
```

The current demonstration model was trained with `uv run --no-sync python -m evaluation.train_synthetic_router`. This creates 160 synthetic examples, trains on the development split, reports synthetic validation metrics, and saves the model to `evaluation/models/xgboost_router.json`. These metrics are only a pipeline smoke result; they are not real-paper performance.

For real training, install XGBoost if needed with `uv pip install --python .venv/Scripts/python.exe xgboost`. Use at least two development documents, a separate validation document, and a separate test document. This safeguards against document leakage; the current two-paper workspace is not enough for all three real-data splits.

## Run experiments

The static Streamlit page does not run or load experiments. To run the optional backend, call `run_experiment(test_rows, experiment_id, strategies)` from Python. This makes paid Groq calls. Each question's retrieved result list is cached in SQLite and shared across all selected versions. Call `clear_retrieval_cache()` after reindexing papers or changing retrieval configuration. Completed question/version rows persist, so rerunning an interrupted experiment with the same ID skips successful rows and retries failed rows.

Model token usage is recorded when the provider returns it. Costs are estimates and appear only if the matching per-million input/output rates are configured in `.env`. No default price is assumed. If prices or token counts are unavailable, cost fields remain empty.

## Human assessment and reported metrics

Human reviewers should score correctness, completeness, visual understanding, and citation accuracy from 1 to 5 using `update_human_scores`. Faithfulness, answer relevance, context precision, and context recall are also reviewer-entered 1–5 values using `update_auxiliary_scores`; no LLM judge is called. Mark visual understanding N/A when irrelevant. The composite human quality is the mean of the available four core review dimensions.

The evaluation helpers calculate routing accuracy/precision/recall/F1, vision recall, unnecessary VLM rate, per-version token/call/cost/latency summaries, p50/p95, standard deviations, bootstrap intervals, and paired comparisons from logged rows. Report counts by category and record whether costs are estimated. A V3 score is not a claim of improvement; compare measured quality and cost on the same held-out questions.

## Reproduce and export

- Dataset: `evaluation/dataset.json` (or your imported dataset file).
- Experiment and retrieval cache: `evaluation/experiments.sqlite3`.
- Trained model and validation report: `evaluation/models/`.
- Experiment result exports can be generated from the SQLite rows with the helper code; the static metrics page itself does not export data.

Commands from the project root:

```powershell
uv sync --no-install-project
uv pip install --python .venv/Scripts/python.exe xgboost
uv run --no-sync streamlit run app.py
uv run --no-sync python -m unittest discover -s tests -v
```

For a presentation, include the dataset hash, experiment ID, test question count, category distribution, model IDs, confidence threshold, rate assumptions, and the exported per-question results. Do not report aggregate values without those details.
