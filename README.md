# Multimodal Research Paper RAG Assistant

Ask questions about research-paper PDFs and get evidence-grounded answers. The app indexes paper text and page images, retrieves relevant evidence, then chooses a text or vision model for each question.

![Whiteboard-style AI system design: PDF indexing, hybrid retrieval, model routing, and grounded answers](docs/assets/architecture-overview.png)

<p align="center"><em>The router model is a synthetic-data demonstration. The static cost figures are examples, not measured savings.</em></p>

## Contents

- [What happens in the app](#what-happens-in-the-app)
- [Architecture pipeline](#architecture-pipeline)
- [How routing works](#how-routing-works)
- [How the ML router was trained](#how-the-ml-router-was-trained)
- [Evaluation: what is real](#evaluation-what-is-real)
- [Run it locally](#run-it-locally)
- [Configuration](#configuration)
- [Repository map](#repository-map)
- [Known limitations](#known-limitations)

## What happens in the app

There are two workflows:

1. **Index papers.** Upload PDFs in the Streamlit sidebar and select **Process PDFs**. The app extracts searchable text and renders each page as an image, then stores text and image embeddings in separate local ChromaDB collections.
2. **Ask a question.** The app searches the indexed evidence, decides whether the question needs visual reasoning, sends the selected evidence to Groq, and displays the answer, sources, and retrieved page images.

The answer model sees retrieved evidence rather than the entire PDF. It is prompted to explain the answer in readable sections, cite paper pages (for example, [paper.pdf, p. 3]), and be clear when the retrieved evidence does not support a claim.

**Privacy note:** PDF parsing, embeddings, and ChromaDB storage run locally. When you ask a question, the selected text and, for vision questions, selected page images are sent to Groq using the API key in your .env file.

## Architecture pipeline

~~~mermaid
flowchart LR
    A[Upload research PDF] --> B[PyMuPDF extracts page text]
    A --> C[PyMuPDF renders page images]
    B --> D[Split into overlapping text chunks]
    D --> E[MiniLM text embeddings]
    C --> F[CLIP page-image embeddings]
    E --> G[(Chroma paper_text)]
    F --> H[(Chroma paper_images)]

    Q[User question] --> I[Semantic text search]
    Q --> J[BM25 lexical search]
    Q --> K[CLIP text-to-image search]
    G --> I
    G --> J
    H --> K
    I --> L[Reciprocal Rank Fusion]
    J --> L
    K --> L
    L --> M{Router}
    M -->|TEXT_ONLY| N[GPT-OSS + retrieved text]
    M -->|VISION_REQUIRED| O[Qwen + retrieved text and page image]
    N --> P[Grounded answer with page citations]
    O --> P
~~~

This is the implementation checked into this repository. Embeddings use local <code>sentence-transformers/all-MiniLM-L6-v2</code> and <code>openai/clip-vit-base-patch32</code>. Earlier notes about hosted BGE embeddings or a hosted CLIP endpoint describe a possible design, not the current app.

### Indexing a PDF

1. <code>src/pdf_processor.py</code> uses PyMuPDF to extract the text layer and render each page to JPEG.
2. <code>src/chunker.py</code> splits page text into chunks. Defaults: 600 words per chunk and 100 words of overlap.
3. <code>src/clients.py</code> embeds text with MiniLM locally on CPU and embeds each page image with CLIP locally on CPU.
4. <code>src/vector_store.py</code> stores text chunks in <code>paper_text</code> and page-image records in <code>paper_images</code>. ChromaDB is saved under <code>data/chroma_db/</code>; rendered images are saved under <code>data/extracted_images/</code>.

### Answering a question

1. <code>src/retriever.py</code> runs MiniLM semantic text search, BM25 keyword search over text, and CLIP text-to-image search.
2. It combines ranked results with **Reciprocal Rank Fusion (RRF)**. RRF combines ranks; it does not assume the distances from different embedding spaces are directly comparable.
3. <code>src/rag_pipeline.py</code> selects evidence and asks the router which model path to use.
4. The chosen model gets the question and retrieved evidence. Vision questions include retrieved page image(s), not only extracted text.
5. <code>app.py</code> renders the answer, route details, source pages, and images in the chat.

Vision prompts are bounded to reduce Groq input-token-limit errors: up to 4,000 characters of retrieved text, the latest 1,000 characters of chat history, and at most two images. The question itself is preserved. Image token usage varies, so these limits reduce the chance of an oversized request but cannot guarantee every request will fit every provider limit.

## How routing works

| Route | Model | Evidence sent |
| --- | --- | --- |
| <code>TEXT_ONLY</code> | Groq GPT-OSS (<code>openai/gpt-oss-120b</code> by default) | Retrieved text |
| <code>VISION_REQUIRED</code> | Groq Qwen (<code>qwen/qwen3.8-27b</code> by default) | Retrieved text and retrieved page image(s) |

When <code>evaluation/models/xgboost_router.json</code> exists and XGBoost can load it, the app tries the classifier first. It extracts features from the question and retrieved results, then predicts whether the request needs vision. If confidence is below <code>ML_ROUTER_CONFIDENCE_THRESHOLD</code> (default <code>0.65</code>), it falls back to the rules. Load or prediction failures also use the rule router.

The rule policy in <code>routing/model_router.py</code> is the fallback:

- Explicit references to figures, charts, graphs, diagrams, images, axes, or legends select vision.
- Text-focused requests, such as asking about an abstract or methodology, can use the text route.
- Retrieving an image alone does not force vision.
- If a visual answer is required but no page image can be loaded, the app shows an error rather than silently returning a text-only answer as if it had inspected the image.

The classifier confidence is not calibrated as a probability of correctness.

## How the ML router was trained

The checked-in XGBoost classifier demonstrates a training and inference path. It was trained on generated examples, not real research-paper questions.

### Training flow

1. <code>evaluation/train_synthetic_router.py</code> creates **160 synthetic examples** from templates for text-only and visual questions.
2. It creates document-separated splits: 80 development examples across two synthetic documents, 40 validation examples from a separate synthetic document, and 40 held-out test examples from another synthetic document.
3. <code>evaluation/ml_router.py</code> converts questions and retrieval results into 14 numeric features. They include question length, visual terms and verbs, comparison terms, result counts, similarity hints, and whether text or image evidence is available.
4. XGBoost trains on the development split. Validation checks the routing threshold and fallback behavior. The held-out test split is not used for training or threshold selection.
5. The script saves <code>evaluation/models/xgboost_router.json</code> and <code>evaluation/models/training_report.json</code>.

The report shows **100% accuracy on 40 synthetic validation examples**. This only demonstrates the software path against generated examples. It does not measure accuracy on real papers or establish that the confidence score predicts correctness. The real evaluation dataset at <code>evaluation/dataset.json</code> is empty.

To evaluate a model on real questions, replace the generated examples with human-labeled questions tied to actual PDFs. Keep documents separate across development, validation, and test, include both routes, and report results on the held-out test set.

### Regenerate the synthetic demonstration model

The starter model is already checked in. To recreate it:

~~~powershell
uv run python -m evaluation.train_synthetic_router
~~~

XGBoost is needed for training. If it is missing from the uv environment:

~~~powershell
uv pip install xgboost
~~~

This command regenerates synthetic examples and the starter model. It does not train on uploaded PDFs or produce real-world accuracy results.

## Evaluation: what is real

The **Routing Metrics** page (<code>pages/1_Routing_Metrics.py</code>) is a static presentation page. It does not run 100 queries, read experiment logs, or measure live cost savings.

It uses these made-up demonstration inputs:

| Example assumption | Value |
| --- | ---: |
| Example questions | 100 |
| Always-vision baseline | 100 vision calls |
| Example routed split | 65 text calls, 35 vision calls |
| Assumed cost per vision call | $0.0030 |
| Assumed cost per text call | $0.0005 |
| Always-vision example total | $0.3000 |
| Routed example total | $0.1375 |
| Example difference | $0.1625 (54.2%) |
| Example reduction in vision calls | 65% |

~~~text
Always-vision example = 100 × $0.0030 = $0.3000
Routed example        = 35 × $0.0030 + 65 × $0.0005 = $0.1375
Difference            = $0.3000 - $0.1375 = $0.1625
Percent difference    = $0.1625 / $0.3000 × 100 = 54.2%
~~~

The costs and route split are **illustrative assumptions**. They are not observed usage, Groq price quotes, or measured savings. No real 100-query benchmark or answer-quality evaluation has been run.

The separate <code>evaluation/</code> package provides optional components for a future real benchmark: dataset validation, experiment execution, SQLite logging, cached retrieval, routing/cost/latency metrics, and human-review score fields. It is not connected to the static metrics page. Running the experiment runner calls Groq and may incur API charges.

The chat can show estimated per-request costs if you configure all four token rates in .env. Those user-supplied rates are estimates, not fetched prices; image input billing may differ from ordinary text token pricing. No prices are configured by default.

## Run it locally

### Requirements

- Python 3.12 (pinned in <code>.python-version</code>)
- <code>uv</code>
- A Groq API key for answer generation

### Install

From the repository root in PowerShell:

~~~powershell
uv sync --no-install-project
Copy-Item .env.example .env
~~~

To enable the checked-in XGBoost router (or regenerate its model), install its optional runtime dependency:

~~~powershell
uv pip install xgboost
~~~

Without XGBoost, the app can still answer questions using the rule-based fallback router.

Add your key to .env:

~~~dotenv
GROQ_API_KEY=your_groq_api_key
~~~

The copy command creates .env only if it does not already exist. If you already have a .env, preserve it and add or update the key without replacing your credentials.

### Start the app

~~~powershell
uv run streamlit run app.py
~~~

Open the local URL printed in the terminal (usually <code>http://localhost:8501</code>), upload PDFs, select **Process PDFs**, and ask a question. The first indexing run downloads MiniLM and CLIP. A GPU is not required; both models are loaded on CPU.

Try a text question and then a question about a figure or diagram. Open **View retrieved sources** to inspect the supporting pages. Retrieved page images appear with the answer when available.

### Optional tests

~~~powershell
uv run python -m unittest discover -s tests -v
~~~

Tests use mocked inference for relevant paths and are intended to run without paid Groq requests.

## Configuration

The app reads .env. Defaults are defined in <code>config.py</code>.

| Variable | Default | Purpose |
| --- | --- | --- |
| <code>GROQ_API_KEY</code> | empty | Required for answer generation |
| <code>GROQ_TEXT_MODEL</code> | <code>openai/gpt-oss-120b</code> | Text-answer model |
| <code>GROQ_VISION_MODEL</code> | <code>qwen/qwen3.8-27b</code> | Vision-answer model |
| <code>ML_ROUTER_CONFIDENCE_THRESHOLD</code> | <code>0.65</code> | Below this score, use rule fallback |
| <code>TOP_K_TEXT</code> | <code>5</code> | Semantic text-search candidates |
| <code>TOP_K_IMAGE</code> | <code>3</code> | CLIP image-search candidates |
| <code>TOP_K_FINAL</code> | <code>4</code> | Default number of fused results |
| <code>CHUNK_SIZE</code> | <code>600</code> | Words per text chunk |
| <code>CHUNK_OVERLAP</code> | <code>100</code> | Overlap between text chunks |
| <code>MAX_IMAGES_PER_QUESTION</code> | <code>2</code> | Images selected by the pipeline |
| <code>MAX_CONTEXT_CHARS</code> | <code>12000</code> | General retrieved-context limit |
| <code>MAX_IMAGE_SIZE</code> | <code>1024</code> | Maximum image side length used for generation |

Vision requests additionally apply fixed limits in <code>src/clients.py</code>: 4,000 characters of retrieved evidence, 1,000 characters of recent chat history, and at most two attached images. The current question is preserved.

Optional token-cost estimates can be configured with:

~~~dotenv
GROQ_TEXT_INPUT_USD_PER_MILLION=
GROQ_TEXT_OUTPUT_USD_PER_MILLION=
GROQ_VISION_INPUT_USD_PER_MILLION=
GROQ_VISION_OUTPUT_USD_PER_MILLION=
~~~

Leave these empty to hide cost estimates. These are configuration values, not fetched prices.

## Repository map

| Path | Responsibility |
| --- | --- |
| <code>app.py</code> | Streamlit PDF upload/indexing flow, chat, sources, and image display |
| <code>config.py</code> | Model, retrieval, chunking, and storage configuration |
| <code>src/pdf_processor.py</code> | PDF text extraction and page rendering |
| <code>src/chunker.py</code> | Overlapping text chunking |
| <code>src/clients.py</code> | Local MiniLM/CLIP embeddings and Groq generation |
| <code>src/vector_store.py</code> | Persistent ChromaDB text and image collections |
| <code>src/retriever.py</code> | Semantic retrieval, BM25, CLIP search, and RRF |
| <code>src/rag_pipeline.py</code> | Retrieval, routing, and answer orchestration |
| <code>routing/model_router.py</code> | Rule-based routing fallback |
| <code>evaluation/train_synthetic_router.py</code> | Synthetic data generation and starter-model training |
| <code>evaluation/ml_router.py</code> | Feature extraction, XGBoost training and prediction |
| <code>evaluation/</code> | Optional dataset, runner, metrics, and SQLite store |
| <code>pages/1_Routing_Metrics.py</code> | Static illustrative metrics page |
| <code>docs/PROJECT_REPORT.md</code> | Detailed project report |
| <code>docs/evaluation.md</code> | Evaluation design and status |
| <code>docs/assets/architecture-overview.png</code> | Generated architecture graphic |
| <code>clip_endpoint/</code> | Separate CLIP endpoint example; not used by main app |
| <code>tests/</code> | Unit tests |

## Known limitations

- The router training data is synthetic. No real-paper routing accuracy has been established.
- The static metrics page contains no measured costs, savings, route split, or quality scores.
- The evaluation question dataset is empty.
- Page-level images are embedded rather than figure crops. Small labels, equations, and dense diagrams may be hard to retrieve or read.
- Scanned PDFs without a text layer need OCR; OCR is not implemented.
- ChromaDB and extracted images are local and ignored by Git. After cloning, upload and process the PDFs again to rebuild the index and page images.
- Groq model availability and account limits can change.
- This is a local research prototype, not a production service.

## Further reading

- [Full project report](docs/PROJECT_REPORT.md)
- [Evaluation design and status](docs/evaluation.md)
