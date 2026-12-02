# Project Report: Multimodal Research Paper RAG Assistant

## 1. Executive summary

This project is a local Streamlit application that indexes research-paper PDFs, retrieves relevant text and page images, and answers questions with a Groq-hosted language model. The chat pipeline uses the trained XGBoost starter router when its artifact is available and falls back to the rule router for low confidence or model-load errors.

The Streamlit **Routing Metrics** page is a static illustration for a hypothetical 100-query workload. **It is not an experiment and its numbers are not measured.** The route split and per-call costs are example assumptions. There has been no live 100-query benchmark, no measured cost saving, and no answer-quality comparison.

The repository also contains an optional evaluation backend for dataset validation, experiment logging, cached retrieval, paired model execution, human scoring, metrics, and XGBoost routing. A starter XGBoost artifact is trained on 160 synthetic examples. The actual evaluation dataset is empty, and no real-paper benchmark or live experimental result set is present.

## 2. What the application does

### PDF indexing

1. A user uploads PDFs in the Streamlit sidebar.
2. `src/pdf_processor.py` uses PyMuPDF to extract page text and render each page as an image.
3. `src/chunker.py` splits extracted text into overlapping word chunks.
4. `src/clients.py` creates text and image embeddings.
5. `src/vector_store.py` stores the records in separate ChromaDB collections named `paper_text` and `paper_images`.

### Actual embedding models in this checkout

The checked-in code currently loads:

- `sentence-transformers/all-MiniLM-L6-v2` locally for text embeddings.
- `openai/clip-vit-base-patch32` locally for page image embeddings and text queries in CLIP's shared image/text space.

Earlier architecture notes mention hosted BGE embeddings and a hosted CLIP endpoint. Those are **not** what the current `src/clients.py` implements. The README and this report describe the code that runs today.

### Retrieval

`src/retriever.py` performs:

- Semantic text retrieval from `paper_text`.
- BM25 lexical retrieval over the stored text chunks.
- CLIP text-to-image retrieval from `paper_images`.
- Reciprocal Rank Fusion (RRF) across the ranked result lists.

The embedding spaces are not mixed numerically. Their ranked outputs are fused. Chroma distances are retained as retrieval metadata for routing and evaluation features.

### Routing and answer generation

`routing/model_router.py` returns a structured decision containing route, confidence, reason, selected model, and image-context requirement.

- `TEXT_ONLY` sends the question and retrieved text to Groq GPT-OSS.
- `VISION_REQUIRED` sends retrieved text and available page images to Groq Qwen.

Explicit visual references such as a named figure, chart, graph, diagram, image, or table select vision. For ambiguous requests, the router considers whether text evidence exists and how relevant the retrieved page images appear by their Chroma distances. An image retrieval result alone does not trigger the vision path. If visual evidence is required but unavailable, the request returns an error rather than silently treating text as visual analysis.

The XGBoost confidence values are not calibrated probabilities. The current artifact was trained on synthetic routing patterns solely to demonstrate the end-to-end ML path. Rule fallback confidence values are policy scores, not probabilities. The chat path uses Groq model IDs configured with `GROQ_TEXT_MODEL` and `GROQ_VISION_MODEL`. Defaults are `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`.

### Streamlit interface

`app.py` supports PDF upload/indexing, chat, source display, route/model/confidence indicators, retrieved page images directly below each answer and in chat history, inference latency, token usage when returned by the API, and configured cost estimates. The inference details view does not dump retrieved text chunks. The vision pipeline preserves image candidates even when RRF ranks text above them. Session counters show text and vision calls. Answer instructions request complete explanations with readable Markdown structure and no unsolicited summary.

`pages/1_Routing_Metrics.py` is separate and static. It does not call the evaluation backend or display live experiment data.

## 3. Static 100-query metrics example

The static page uses these hard-coded illustrative assumptions:

| Item | Example value |
| --- | ---: |
| Query count | 100 |
| Always-VLM baseline | 100 vision calls |
| Routed scenario | 65 text calls, 35 vision calls |
| Example cost per vision call | $0.0030 |
| Example cost per text call | $0.0005 |

The resulting arithmetic is:

```text
Always-VLM example cost = 100 × $0.0030 = $0.3000
Routed example cost     = 35 × $0.0030 + 65 × $0.0005 = $0.1375
Example savings         = $0.3000 - $0.1375 = $0.1625
Example cost reduction  = $0.1625 / $0.3000 × 100 = 54.2%
Example VLM reduction   = (100 - 35) / 100 × 100 = 65%
```

These values are **made-up presentation assumptions**. The per-call costs are not Groq's quoted prices, do not use actual token counts, and do not account for variation in prompt or response length. The 65/35 route distribution was not observed from real questions. The 54.2% and 65% figures are only arithmetic consequences of those assumptions.

The page intentionally displays no answer quality, accuracy, faithfulness, citation, or latency scores. Those require actual benchmark questions and measured outputs. Do not cite the static figures as study results.

## 4. Optional experimental evaluation backend

The `evaluation/` package is a separate backend; it is not wired into the static metrics page.

### Dataset schema

`evaluation/dataset.json` currently contains an empty list. Dataset rows support:

- `question_id`, `question`, `document_id`, and `category`.
- Expected route (`TEXT_ONLY` or `VISION_REQUIRED`).
- Relevant page numbers and evidence references.
- Ground-truth answer or evaluation criteria.
- Document-separated `development`, `validation`, and `test` splits.
- An optional `synthetic` marker for generated questions that have not been validated by a human.

The dataset module supports CSV/JSON validation and CSV export. It does not create a question benchmark from the PDFs.

### Paired experiment runner

`evaluation/runner.py` defines:

- **V1: Always VLM** — use Qwen for every question, adding retrieved page images where available.
- **V2: Rule-based** — use the current `route_query` policy.
- **V3: ML-based** — use a trained XGBoost classifier, with a rule-based fallback below the confidence threshold.

The runner retrieves once per question, caches the retrieval snapshot in SQLite, and reuses the same selected text and visual evidence references across selected strategies. Successful question/strategy rows are persisted so reruns with the same experiment ID skip completed work. API errors are stored on their rows and can be retried.

Running the experiment backend invokes Groq and may incur charges. The static metrics page never invokes it.

### Experiment logging and metrics

`evaluation/store.py` persists experiment metadata, results, human scores, and retrieval cache rows in `evaluation/experiments.sqlite3`.

The metrics helper computes routing accuracy, precision, recall, F1, vision recall, unnecessary vision invocation rate, route counts, available token usage and configured estimated costs, average/median/P95 latency, standard deviations, quality summaries, bootstrap intervals, and paired comparisons. Empty or unavailable measurements remain empty. Costs are only estimated when token counts and user-configured per-million input/output rates are available.

Human scoring fields cover correctness, completeness, visual understanding, citation accuracy, faithfulness, answer relevance, context precision, and context recall. The project does not run an automatic LLM judge.

### XGBoost training path

`evaluation/ml_router.py` extracts query and retrieval features, including query length, visual-reference terms, result counts, distance-derived relevance, and text/image evidence availability. It trains only on development rows, reports validation metrics and feature importance, and refuses document overlap across development, validation, and test. Test rows are not used for training or threshold selection.

XGBoost is an optional dependency. Install it with:

```powershell
uv pip install --python .venv/Scripts/python.exe xgboost
```

The checked-in starter artifact was generated with `python -m evaluation.train_synthetic_router`. The script creates 160 synthetic routing examples across two development shards, one validation shard, and one held-out test shard. The model is saved at `evaluation/models/xgboost_router.json`, and a synthetic-only training report is saved next to it. It scored 100% on its 40 synthetic validation rows; this is a software-path smoke result, not a measure of real-paper quality. Training a real model requires human-labeled questions from at least two development documents plus separate validation and test documents. Only two PDFs are currently indexed, so the current workspace cannot yet meet that real-data split requirement.

## 5. Setup and operation

### Install

With Python 3.12+ in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. Default generation models:

```dotenv
GROQ_TEXT_MODEL=openai/gpt-oss-120b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```

The local embedding models download on first use. No GPU is required by the current client setup.

### Start Streamlit

```powershell
streamlit run app.py
```

Upload PDFs and select **Process PDFs**. Ask a text question or one that explicitly asks about visual evidence. The static **Routing Metrics** page appears in Streamlit navigation.

### Test suite

```powershell
python -m unittest discover -s tests -v
```

The latest local run passed **21 tests**. Coverage includes router choices, dataset validation, metrics behavior, SQLite persistence, document-leakage validation, mocked strategy execution, and mocked Groq failure handling. Tests do not call paid inference.

## 6. Repository map

| Path | Responsibility |
| --- | --- |
| `app.py` | Main Streamlit chat and PDF indexing UI |
| `config.py` | Environment-backed model and retrieval configuration |
| `src/pdf_processor.py` | PDF text extraction and page image rendering |
| `src/chunker.py` | Text chunking |
| `src/clients.py` | Local embeddings, image preparation, Groq generation |
| `src/retriever.py` | Semantic, BM25, CLIP retrieval and RRF |
| `src/vector_store.py` | ChromaDB collection storage |
| `src/rag_pipeline.py` | Retrieval → route → generation pipeline |
| `routing/model_router.py` | Rule-based inference routing policy |
| `pages/1_Routing_Metrics.py` | Static illustrative metric page |
| `evaluation/` | Dataset helpers, SQLite logging, runner, metrics, XGBoost router |
| `tests/` | Unit tests with mocked inference |
| `clip_endpoint/` | Older custom CLIP endpoint service; not used by current main-app embedding client |
| `docs/evaluation.md` | Evaluation dataset and optional backend notes |

## 7. Known limitations and interpretation

- The static metrics are hypothetical. There is no measured 100-query result or demonstrated cost reduction yet.
- The evaluation question dataset is empty; question quality and expected routes require human review.
- Only two PDFs are currently indexed. More distinct documents are needed for document-separated XGBoost development, validation, and test splits.
- The available XGBoost model was trained on synthetic examples; real-paper training and evaluation remain outstanding.
- The static metrics use assumed average per-call costs rather than actual token pricing; actual costs vary with usage and provider rates.
- The chat uses an XGBoost artifact trained on synthetic examples, with rule fallback. This demonstrates routing, but does not establish real-paper performance.
- Local CLIP uses page-level embeddings, not figure crops; small labels, equations, and dense diagrams can be missed.
- Text extraction relies on the PDF text layer and does not provide OCR for scanned pages.
- Current embedding code differs from the earlier proposed BGE/hosted-CLIP architecture; switching to those services would be separate implementation work.
- The app is for research and experimentation, not production deployment.
