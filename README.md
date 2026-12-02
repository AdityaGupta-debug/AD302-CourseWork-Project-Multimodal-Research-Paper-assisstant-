# Multimodal Research Paper RAG Assistant

A Streamlit application for indexing research-paper PDFs and answering questions using retrieved text and page images. Text questions use Groq GPT-OSS; questions that need visual reasoning use Groq Qwen.

> **Evaluation figures on the metrics page are illustrative, not measured.** No 100-query experiment has been run. The assumptions and calculations are shown below so the example cannot be mistaken for a real result.

## Project at a glance

1. Upload PDFs in Streamlit.
2. Extract page text and render each page with PyMuPDF.
3. Embed and index text chunks and page images in separate ChromaDB collections.
4. Retrieve with semantic text search, BM25, and CLIP image search; combine ranked results using Reciprocal Rank Fusion (RRF).
5. Route the question to a text-only or vision-capable Groq model.
6. Return a grounded response with source and page citations.

### Actual embedding implementation

The current source code loads `sentence-transformers/all-MiniLM-L6-v2` and `openai/clip-vit-base-patch32` locally on CPU. It does **not** currently use hosted BGE embeddings or a hosted CLIP endpoint, despite those appearing in earlier architecture notes and old environment examples. The README describes the checked-in code, not that earlier intended design.

## Model routing

The rule-based fallback router lives in `routing/model_router.py`. When `evaluation/models/xgboost_router.json` exists, the chat pipeline first uses the trained XGBoost classifier. If the classifier is uncertain or unavailable, it falls back to the rules.

- **TEXT_ONLY:** GPT-OSS answers from retrieved text.
- **VISION_REQUIRED:** Qwen receives the retrieved page images plus text evidence.

Explicit references to figures, charts, graphs, diagrams, images, and tables select the vision route. For ambiguous questions, the router considers the available text and CLIP retrieval distances. Retrieving an image alone does not trigger vision. A failed visual request is surfaced as an error rather than silently downgraded to a text answer.

The current starter model was trained on 160 **synthetic routing examples**. It scored 100% on 40 synthetic validation rows; this only confirms the training/inference path works and says nothing about accuracy on real paper questions. The routing confidence is not calibrated. Replace the synthetic examples with human-labeled paper questions before making performance claims. The checked model ID defaults are `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`; verify current availability in Groq's [model catalog](https://console.groq.com/docs/models) and [vision documentation](https://console.groq.com/docs/vision).

## Static routing metrics page

`pages/1_Routing_Metrics.py` is a **static presentation page**. It has no experiment controls and does not read live experiment results.

| Example assumption | Value |
| --- | ---: |
| Example questions | 100 |
| Always-VLM calls | 100 |
| Routed text calls | 65 |
| Routed vision calls | 35 |
| Example cost per vision call | $0.0030 |
| Example cost per text call | $0.0005 |
| Always-VLM example total | $0.3000 |
| Routed example total | $0.1375 |
| Example savings | $0.1625 (54.2%) |
| Example vision-call reduction | 65% |

Calculation: `baseline = 100 × $0.0030 = $0.3000`; `routed = 35 × $0.0030 + 65 × $0.0005 = $0.1375`; `savings = $0.3000 − $0.1375 = $0.1625`; `reduction = $0.1625 ÷ $0.3000 × 100 = 54.2%`.

The per-call costs and 65/35 split are **made-up demonstration assumptions**, not measured app usage, token-based billing, or Groq price quotes. The page marks them as illustrative. It makes no answer-quality, routing-accuracy, or latency claim. Do not report these numbers as experimental findings.

## Setup

Python 3.12 or later is recommended. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. The default model variables are:

```dotenv
GROQ_TEXT_MODEL=openai/gpt-oss-120b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```

Embedding models download on first run. GPU is not required. The old Hugging Face and CLIP endpoint variables in `.env.example` are not read by the current embedding code.

## Run the app

```powershell
streamlit run app.py
```

Upload one or more PDFs, select **Process PDFs**, then ask a question. Streamlit's page navigation includes **Routing Metrics** for the static example.

## Inference diagnostics and cost estimates

Chat responses are formatted as detailed explanations with clear headings, full sentences, and citations; the model is instructed not to prepend a summary unless requested. Retrieved page images are displayed directly below the answer and in chat history. The inference details expander no longer dumps raw text chunks. For vision-routed questions, the pipeline ensures the top retrieved page images are included even if RRF ranks many text chunks above them. Enable **Show routing debug details** for route data. Session counters track text and vision calls.

The chat app only estimates per-call cost if you set all four model-specific token rates in `.env`. These are user-supplied estimates, not defaults:

```dotenv
GROQ_TEXT_INPUT_USD_PER_MILLION=
GROQ_TEXT_OUTPUT_USD_PER_MILLION=
GROQ_VISION_INPUT_USD_PER_MILLION=
GROQ_VISION_OUTPUT_USD_PER_MILLION=
```

Image token billing may differ from ordinary text-token pricing.

## Evaluation code and current status

An optional evaluation backend is under `evaluation/`. It includes question dataset validation, SQLite experiment logging, cached retrieval, paired V1/V2/V3 execution, routing and cost/latency metrics, reviewer score fields, and an XGBoost training/prediction path with document-separated development, validation, and test splits.

The chat app now loads a starter XGBoost model trained from `evaluation/synthetic_router_training.json` using `python -m evaluation.train_synthetic_router`. This is synthetic demonstration training, not a real-paper benchmark. The evaluation dataset at `evaluation/dataset.json` remains empty; no live inference experiment was run. A genuine evaluation model needs human-labeled questions and more documents for document-separated development, validation, and test splits. See [docs/evaluation.md](docs/evaluation.md) and the full [project report](docs/PROJECT_REPORT.md).

## Tests

Run the tests without paid model calls:

```powershell
python -m unittest discover -s tests -v
```

The current suite covers routing choices, dataset validation, metric calculations, SQLite persistence, document leakage checks, and mocked experiment execution.

## Limitations

- The rule router is not a trained classifier, and its confidence is not calibrated.
- The evaluation page shows a fixed illustrative scenario; it is not a dashboard of measurements.
- The evaluation dataset is empty, and no actual 100-query benchmark or cost comparison exists.
- Page-level images are used instead of figure crops. CLIP may miss small chart labels, equations, or dense diagrams.
- PDF text extraction uses the text layer; scanned PDFs need OCR.
- API failures are displayed in Streamlit. Vision-dependent requests are not silently answered with a text-only model.
- This project is for local research and experimentation, not production deployment.
