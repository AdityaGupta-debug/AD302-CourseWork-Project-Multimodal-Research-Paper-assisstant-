# Multimodal Research Paper RAG Assistant

Streamlit app for indexing research-paper PDFs and answering questions with hybrid text and image retrieval.

## Architecture

- PyMuPDF extracts page text and renders each page to an image.
- `sentence-transformers/all-MiniLM-L6-v2` creates local text embeddings.
- Local `openai/clip-vit-base-patch32` creates image embeddings and embeds text queries into the shared image/text space.
- ChromaDB stores `paper_text` and `paper_images`; semantic text search, BM25, and CLIP image results are fused with Reciprocal Rank Fusion.
- `routing/model_router.py` selects a text-only or vision-required generation route after retrieval.
- Groq GPT-OSS handles text-only questions. Groq Qwen handles questions that need visual evidence; only this route receives retrieved page images.

The router uses explicit visual references, query intent, available text evidence, and image retrieval distances. A CLIP result by itself never selects vision. If visual evidence is required but unavailable or unreadable, the request fails visibly instead of being answered as if a visual inspection occurred.

## Setup

Python 3.12 or later is recommended (see `pyproject.toml`). In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. The defaults below are the documented Groq IDs checked for this implementation:

```dotenv
GROQ_TEXT_MODEL=openai/gpt-oss-120b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```

The GPT-OSS model accepts text input; Qwen 3.8 27B supports image input (up to three images per request). Models can change availability; check Groq's [supported model catalog](https://console.groq.com/docs/models) and [vision guide](https://console.groq.com/docs/vision) before changing IDs. Never set the text model to a vision-only model or pass images through the text route.

Embedding models are downloaded by Transformers/Sentence Transformers on first run. GPU is not required; this app configures them for CPU. HF token and custom CLIP endpoint variables in older `.env` files are not used by the current `src/clients.py` implementation.

## Run

```powershell
streamlit run app.py
```

Upload PDFs in the sidebar and choose **Process PDFs**. Ask a text question or a question that names a figure, chart, graph, table, or diagram.

## Routing and diagnostics

Each response displays the route, selected model, and confidence. Enable **Show routing debug details** to inspect the reason, retrieved text chunks, visual evidence, retrieval/generation/total latency, and token usage when Groq returns it. The sidebar counts text and vision calls for the current Streamlit session; selected models and route decisions are also printed to the app log.

Estimated cost is displayed only when all four optional per-million-token rates are configured in `.env`:

```dotenv
GROQ_TEXT_INPUT_USD_PER_MILLION=
GROQ_TEXT_OUTPUT_USD_PER_MILLION=
GROQ_VISION_INPUT_USD_PER_MILLION=
GROQ_VISION_OUTPUT_USD_PER_MILLION=
```

These are user-provided values; the app labels the result as an estimate and does not assume pricing. Image-token billing may differ from ordinary text-token rates.

## Tests

Run routing tests without making paid API calls:

```powershell
python -m unittest discover -s tests -v
```

To exercise both model paths end-to-end, configure the Groq API key, index a paper, then ask a text question such as “Summarize the abstract” and a visual question such as “Explain Figure 3.” Check the displayed route/model and the session counters. Text questions should increment `TEXT_ONLY`; visual questions with a retrieved page image should increment `VISION_REQUIRED`.

## Limitations

- The routing classifier is rule-based and is designed to be replaceable by a trained classifier. Confidence is a policy score, not a calibrated probability.
- Image relevance uses Chroma cosine distance and a conservative threshold only for ambiguous questions. CLIP may miss fine chart details, equations, small labels, and dense diagrams.
- Page-level images are used instead of figure crops. Large pages are resized before inference.
- Scanned PDFs need OCR; text extraction currently uses PyMuPDF's text layer.
- If Groq rejects a model ID, API key, request size, or vision payload, Streamlit shows the resulting error. There is deliberately no silent downgrade from vision to text.
- The app is intended for local research and experimentation, not production deployment.
