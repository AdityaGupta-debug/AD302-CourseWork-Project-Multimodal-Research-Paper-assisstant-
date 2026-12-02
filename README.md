# Multimodal Research Paper RAG Assistant

Ask questions about research-paper PDFs and get evidence-grounded answers. The app indexes paper text and page images, retrieves relevant evidence, then chooses a text or vision model for each question.

![Whiteboard-style AI system design: PDF indexing, hybrid retrieval, model routing, and grounded answers](docs/assets/architecture-overview.png)

<p align="center"><em>The router model is a synthetic-data demonstration. The static cost figures are examples, not measured savings.</em></p>

## Contents

- [What happens in the app](#what-happens-in-the-app)
- [Architecture pipeline](#architecture-pipeline)
- [Indexing and local data](#indexing-and-local-data)
- [Retrieval details](#retrieval-details)
- [How routing works](#how-routing-works)
- [How the ML router was trained](#how-the-ml-router-was-trained)
- [Evaluation: what is real](#evaluation-what-is-real)
- [Evaluation backend: measured experiments](#evaluation-backend-measured-experiments)
- [Run it locally](#run-it-locally)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Repository map](#repository-map)
- [Known limitations](#known-limitations)

## What happens in the app

There are two workflows:

1. **Index papers.** Upload PDFs in the Streamlit sidebar and select **Process PDFs**. The app extracts searchable text and renders each page as an image, then stores text and image embeddings in separate local ChromaDB collections.
2. **Ask a question.** The app searches the indexed evidence, decides whether the question needs visual reasoning, sends the selected evidence to Groq, and displays the answer, sources, and retrieved page images.

The answer model sees retrieved evidence rather than the entire PDF. It is prompted to explain the answer in readable sections, cite paper pages (for example, [paper.pdf, p. 3]), and be clear when the retrieved evidence does not support a claim.

**Privacy note:** PDF parsing, embeddings, and ChromaDB storage run locally. When you ask a question, the selected text and, for vision questions, selected page images are sent to Groq using the API key in your .env file.

**RAG** means retrieval-augmented generation: the app searches your indexed papers first, then provides the most relevant evidence to a language model. The XGBoost router is a small classifier that chooses the answer route; it does not generate the answer. GPT-OSS or Qwen generates the response.

### The models and storage, in plain language

| Component | Role in this app |
| --- | --- |
| MiniLM (<code>all-MiniLM-L6-v2</code>) | Turns text chunks and questions into vectors for semantic text search |
| CLIP (<code>clip-vit-base-patch32</code>) | Places page images and text queries into a shared vector space for image search |
| ChromaDB | Persists the text and image vectors with source, page, and image-path metadata |
| BM25 | Finds literal word overlap, useful for names, abbreviations, and exact terminology |
| XGBoost | Predicts whether a query should use the text route or vision route |
| Rule router | Provides a transparent fallback decision when XGBoost is missing or uncertain |
| GPT-OSS / Qwen | Generate the final grounded answer through the Groq API |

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

Text is chunked **within each page**, so a text chunk never spans two pages. Each chunk's metadata stores the PDF filename, one-based page number, and chunk index. Each image record stores the source filename, page number, and image path. The chat uses these fields to show source pages and construct page citations.

### Indexing and local data

The document index belongs to this local checkout. These data files are ignored by Git:

| Path | Contents | How to recreate |
| --- | --- | --- |
| <code>data/uploaded_pdfs/</code> | PDFs uploaded in the app | Upload the PDFs again after cloning |
| <code>data/extracted_images/</code> | Rendered JPEG page images | Process those PDFs again |
| <code>data/chroma_db/</code> | Persistent text and image collections | Process those PDFs again |
| <code>evaluation/experiments.sqlite3</code> | Optional experiment records and retrieval cache | Created when the evaluation backend runs |

The **Replace existing index** checkbox deletes both Chroma collections and the extracted page images before processing the uploaded PDFs. Leave it unchecked to add or update records. Record IDs use PDF filenames, pages, and chunk indexes; give different papers unique filenames to avoid record-ID collisions.

GitHub contains the code and starter router artifact, not your PDFs, Chroma index, or page renders. After cloning, upload and process your papers before asking questions. If an old Chroma record refers to an image path that no longer exists, reprocess that PDF to regenerate the page image and update its metadata.

### Answering a question

1. <code>src/retriever.py</code> runs MiniLM semantic text search, BM25 keyword search over text, and CLIP text-to-image search.
2. It combines ranked results with **Reciprocal Rank Fusion (RRF)**. RRF combines ranks; it does not assume the distances from different embedding spaces are directly comparable.
3. <code>src/rag_pipeline.py</code> selects evidence and asks the router which model path to use.
4. The chosen model gets the question and retrieved evidence. Vision questions include retrieved page image(s), not only extracted text.
5. <code>app.py</code> renders the answer, route details, source pages, and images in the chat.

Vision prompts are bounded to reduce Groq input-token-limit errors: up to 4,000 characters of retrieved text, the latest 1,000 characters of chat history, and at most two images. The question itself is preserved. Image token usage varies, so these limits reduce the chance of an oversized request but cannot guarantee every request will fit every provider limit.

### Retrieval details

All three retrieval methods run before the route is chosen:

1. **Semantic text search:** MiniLM embeds the question; Chroma returns nearby text-chunk embeddings by cosine distance.
2. **Lexical text search:** the custom BM25 implementation scores the question terms against the stored text corpus. Its constants are <code>k1 = 1.5</code> and <code>b = 0.75</code>.
3. **Visual search:** CLIP embeds the question in its shared text/image space; Chroma returns nearby page-image embeddings.

Each method returns a ranked list. Reciprocal Rank Fusion (RRF) assigns a result at rank <em>r</em> the score contribution <code>1 / (60 + r)</code> for that list, then adds contributions when the same record appears in multiple lists. This combines ranks without treating raw distances from different embedding spaces as directly comparable.

Defaults are 5 semantic text results, 3 CLIP image results, and 4 final fused results. For a vision route, the pipeline keeps the top fused text evidence and separately appends the highest-ranked available page images, up to the configured maximum. This means a relevant image still reaches Qwen when text results occupy the top fused positions.

If you copied <code>.env.example</code>, its explicit top-k values (8 text, 8 image, 5 fused) override those source-code defaults. Environment variables always take precedence over the defaults in <code>config.py</code>.

### Evidence sent to the answer model

The text route sends retrieved text and source/page metadata to GPT-OSS. It does not send the page-image binary. If an image record appears in the fused results, its source/page marker may be included as context, but the actual image is only attached on the vision route.

The vision route sends the selected text context plus the retrieved page image(s) to Qwen. Before sending, page images are resized to at most 1,024 pixels on their longest side and encoded as JPEG. The question is preserved while older chat history and retrieved text are bounded to reduce the chance of a Groq 413 input-token error.

The answer prompt asks for readable explanations, headings for multi-part answers, definitions of technical terms, and citations in the form <code>[filename.pdf, p. 3]</code>. The application supplies the retrieved source/page metadata, but it does not run a second citation checker or guarantee generated claims are correct. Check answers against the page images and source list shown in the chat.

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

### Which route is selected?

The pipeline retrieves text and image candidates first. It computes a rule-router decision, then attempts XGBoost if <code>evaluation/models/xgboost_router.json</code> exists. A confident XGBoost output selects its route. If XGBoost is below the 0.65 threshold, cannot load, or raises an error, the precomputed rule decision is used. The UI shows the selected route, model, confidence, and reason in **Inference details**; enable **Show routing debug details** for the expanded routing data.

The rule policy checks explicit visual language first (for example, “explain Figure 2” or “read the chart axes”). For less explicit questions it considers whether text evidence exists and whether the retrieved image distance indicates a relevant visual result. A retrieved image alone does not cause a vision call. Because all retrieval searches run before routing, the model router primarily chooses the answer-generation model; it does not skip the text, BM25, or CLIP retrieval work.

## How the ML router was trained

The checked-in XGBoost classifier demonstrates a training and inference path. It was trained on generated examples, not real research-paper questions.

### Training flow

1. <code>evaluation/train_synthetic_router.py</code> creates **160 synthetic examples** from templates for text-only and visual questions.
2. It creates document-separated splits: 80 development examples across two synthetic documents, 40 validation examples from a separate synthetic document, and 40 held-out test examples from another synthetic document.
3. <code>evaluation/ml_router.py</code> converts questions and retrieval results into 14 numeric features. They include question length, visual terms and verbs, comparison terms, result counts, similarity hints, and whether text or image evidence is available.
4. XGBoost trains on the development split. Validation checks the routing threshold and fallback behavior. The held-out test split is not used for training or threshold selection.
5. The script saves <code>evaluation/models/xgboost_router.json</code> and <code>evaluation/models/training_report.json</code>.

The feature vector contains 14 values: query character count, query word count, indicators for figure/chart/diagram/table language, visual verbs, comparison language, text and image result counts, best text and image similarity hints, and indicators for available text evidence and an image path. The starter uses 160 XGBoost trees, depth 3, learning rate 0.05, subsample and column sample rates of 0.9, and random seed 17. Prediction uses a fixed 0.65 confidence threshold; a lower-confidence prediction falls back to the rule router. The threshold is not calibrated, and this starter training script does not tune it.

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

### Train with human-labeled questions

For a real-paper router, first index the source PDFs into the local Chroma collections and prepare a JSON or CSV dataset with the fields described in [Evaluation backend: measured experiments](#evaluation-backend-measured-experiments). The dataset must include at least two development documents, a separate validation document, and a separate held-out test document. Document IDs must not overlap between development, validation, and test, and the development set must contain both route labels. Include both labels in validation and test as well when you need per-class metrics. Install XGBoost if needed, then run this from the repository root:

~~~python
from evaluation.dataset import import_dataset
from evaluation.runner import prepare_ml_rows
from evaluation.ml_router import train_router

questions = import_dataset("evaluation/dataset.json")
rows_with_retrieval_features = prepare_ml_rows(questions)
report = train_router(rows_with_retrieval_features, "evaluation/models")
print(report)
~~~

<code>prepare_ml_rows</code> queries the currently indexed papers to attach retrieval features to each question. <code>train_router</code> writes a new model to the path used by the app. Its report contains validation metrics; it deliberately does not report test performance. Evaluate on the untouched test documents after training and report those results separately. The committed synthetic artifact will be replaced when a new model is trained into the same directory.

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

## Evaluation backend: measured experiments

The evaluation backend is separate from the static Routing Metrics page. It can run paired inference strategies over a human-reviewed dataset and write per-question records to SQLite. The checked-in dataset is currently empty, so there are no real experiment rows or measured findings to report.

### Dataset format

JSON must contain a list of question objects. CSV is also supported. The required fields are:

| Field | Meaning |
| --- | --- |
| <code>question_id</code> | Stable unique identifier for this question |
| <code>question</code> | The prompt to send to the app |
| <code>document_id</code> | Stable identifier for the source paper; used to prevent split leakage |
| <code>category</code> | One of <code>factual</code>, <code>abstract_introduction</code>, <code>methodology</code>, <code>multi_document</code>, <code>figure_diagram</code>, <code>chart_graph</code>, or <code>text_visual</code> |
| <code>expected_route</code> | Human-labeled <code>TEXT_ONLY</code> or <code>VISION_REQUIRED</code> |
| <code>relevant_page_numbers</code> | Page numbers containing evidence for this question |
| <code>evaluation_reference</code> | Expected answer or criteria reviewers should use |
| <code>evidence_refs</code> | Expected source/page/chunk references |
| <code>split</code> | <code>development</code>, <code>validation</code>, or <code>test</code> |
| <code>synthetic</code> | Optional Boolean; use true for generated questions not validated by a human |

Example row:

~~~json
[
  {
    "question_id": "paper_a_001",
    "question": "Explain the attention formula in Figure 2.",
    "document_id": "paper-a",
    "category": "figure_diagram",
    "expected_route": "VISION_REQUIRED",
    "relevant_page_numbers": [3],
    "evaluation_reference": "Explain the query-key dot product, scaling, softmax, and weighted value sum shown in Figure 2.",
    "evidence_refs": [{"source": "paper-a.pdf", "page": 3}],
    "split": "development",
    "synthetic": false
  }
]
~~~

<code>evaluation.dataset.import_dataset</code> validates required fields, route names, categories, split names, and unique question IDs. Keep all questions from one paper in the same split. For training, use at least two development documents plus separate validation and test documents; development, validation, and test document IDs must be disjoint. Include both route classes in development, and include both in validation and test when you need per-class metrics.

### Run the paired experiment runner

The runner compares these strategies on the same cached retrieval results:

| Strategy | Behavior |
| --- | --- |
| <code>V1: Always VLM</code> | Always selects the vision route and calls Qwen, attaching retrieved images when available |
| <code>V2: Rule-based</code> | Uses <code>routing/model_router.py</code> to choose text or vision |
| <code>V3: ML-based</code> | Uses the XGBoost artifact and falls back to the rule router below the confidence threshold |

Before running: upload and index the dataset's PDFs in this project's Chroma index, populate the dataset with human-reviewed labels, configure your Groq key and optional token rates, and install XGBoost for V3. The runner makes Groq calls and can incur API charges. It uses the same page-level retrieval and generation components as the app; it is not an offline simulator.

The backend exposes Python functions rather than a command-line evaluation command. This example creates an experiment, executes all strategies, and prints metrics by strategy:

~~~python
import hashlib
from pathlib import Path

from evaluation.dataset import import_dataset
from evaluation.runner import run_experiment, STRATEGIES
from evaluation.store import create_experiment, get_results
from evaluation.metrics import strategy_metrics, routing_metrics

dataset = import_dataset("evaluation/dataset.json")
if not dataset:
    raise ValueError("Add human-reviewed questions before running an experiment.")

dataset_hash = hashlib.sha256(Path("evaluation/dataset.json").read_bytes()).hexdigest()
experiment_id = create_experiment("paper-rag-comparison", dataset_hash)
run_experiment(dataset, experiment_id, strategies=STRATEGIES)

rows = get_results(experiment_id)
for strategy in STRATEGIES:
    strategy_rows = [row for row in rows if row["strategy"] == strategy]
    print(strategy, strategy_metrics(strategy_rows))
    print("Routing:", routing_metrics(strategy_rows))
print("Experiment ID:", experiment_id)
~~~

The first run computes retrieval and caches those results in <code>evaluation/experiments.sqlite3</code>; all strategies for a question then reuse that snapshot. Successful question/strategy rows are skipped if the same experiment is resumed; failed rows can be retried. After reindexing PDFs or changing retrieval settings, clear the retrieval cache with <code>evaluation.store.clear_retrieval_cache()</code> before starting a new run. Create a new experiment ID for a new dataset or configuration.

### Review answers and interpret measurements

The runner records selected route/model, confidence, routing reason, input/output tokens when returned by Groq, estimated cost when rates are configured, latency, answer, expected evidence, retrieved references, and API errors. Missing token usage or missing price rates result in blank cost fields; the code does not invent prices.

Human reviewers can add 1–5 ratings for correctness, completeness, visual understanding, and citation accuracy with <code>evaluation.store.update_human_scores</code>. The helper averages the non-empty core ratings into <code>human_quality</code>. Reviewers can separately enter faithfulness, answer relevance, context precision, and context recall with <code>update_auxiliary_scores</code>. The project does not call an LLM judge.

<code>routing_metrics</code> reports routing accuracy, vision precision/recall/F1, a confusion matrix, and the unnecessary-vision rate. <code>strategy_metrics</code> reports call counts, estimated costs, latency summaries, and available human/auxiliary scores. Bootstrap helpers provide intervals for eligible samples. A cost result is only meaningful when token usage, configured rate assumptions, and a representative held-out workload are available. Report the sample size, categories, model IDs, threshold, dataset hash, and whether costs are estimates.

## Run it locally

### Requirements

- Python 3.12 (pinned in <code>.python-version</code>)
- <code>uv</code>
- A Groq API key for answer generation

### Install

From the repository root in PowerShell:

~~~powershell
uv sync
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

In Command Prompt, the equivalent is:

~~~bat
uv sync
if not exist .env copy .env.example .env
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

The conditional copy keeps an existing .env intact. Open that file in a text editor and set <code>GROQ_API_KEY</code>. Keep the key private; do not commit .env.

### Start the app

~~~powershell
uv run streamlit run app.py
~~~

Open the local URL printed in the terminal (usually <code>http://localhost:8501</code>), upload PDFs, select **Process PDFs**, and ask a question. The first indexing run downloads MiniLM and CLIP. A GPU is not required; both models are loaded on CPU.

The <code>uv run</code> command selects the project environment and runs the app. You do not need to activate <code>.venv</code> first. This repository is configured as a non-package Streamlit application, so <code>uv</code> installs dependencies without trying to build a missing importable package. If the environment needs to be refreshed after pulling changes, run <code>uv sync</code> from the repository root.

Try a text question and then a question about a figure or diagram. Open **View retrieved sources** to inspect the supporting pages. Retrieved page images appear with the answer when available.

### Using the Streamlit interface

- **Upload PDF files:** accepts one or more PDFs in the sidebar.
- **Process PDFs:** extracts text, renders pages, creates both embedding types, and reports page/chunk/image counts.
- **Replace existing index:** clears the current text/image collections and saved page renders, then indexes the uploaded set.
- **Chat input:** ask a question about the indexed papers. Use an explicit visual reference such as “Explain Figure 2” when you want the diagram/chart itself interpreted.
- **View retrieved sources:** inspect which documents, pages, and modalities were selected for an answer.
- **Inference details:** view route, model, confidence, retrieval/generation latency, prompt/completion tokens when returned, and cost estimate only when rates are configured.
- **Show routing debug details:** adds routing diagnostics to the inference expander and console output.
- **This session counters:** count text/vision calls in the current Streamlit session. They are temporary UI counters, not a persisted benchmark.
- **Routing Metrics page:** presents the hard-coded illustrative 100-question arithmetic described above. It does not use the session counters or query logs.

### Optional tests

~~~powershell
uv run python -m unittest discover -s tests -v
~~~

Tests use mocked inference for relevant paths and are intended to run without paid Groq requests.

The current tests cover routing behavior, evaluation dataset validation and metrics, SQLite persistence, document-split leakage checks, mocked paired-runner behavior, and Groq error handling. They do not evaluate answer quality on the PDF collection.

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
| <code>GROQ_TEXT_INPUT_USD_PER_MILLION</code> | unset | Optional rate used to estimate text-model input cost |
| <code>GROQ_TEXT_OUTPUT_USD_PER_MILLION</code> | unset | Optional rate used to estimate text-model output cost |
| <code>GROQ_VISION_INPUT_USD_PER_MILLION</code> | unset | Optional rate used to estimate vision-model input cost |
| <code>GROQ_VISION_OUTPUT_USD_PER_MILLION</code> | unset | Optional rate used to estimate vision-model output cost |

Vision requests additionally apply fixed limits in <code>src/clients.py</code>: 4,000 characters of retrieved evidence, 1,000 characters of recent chat history, and at most two attached images. The current question is preserved.

Optional token-cost estimates can be configured with:

~~~dotenv
GROQ_TEXT_INPUT_USD_PER_MILLION=
GROQ_TEXT_OUTPUT_USD_PER_MILLION=
GROQ_VISION_INPUT_USD_PER_MILLION=
GROQ_VISION_OUTPUT_USD_PER_MILLION=
~~~

Leave these empty to hide cost estimates. These are configuration values, not fetched prices. The app multiplies Groq's returned input/output token counts by the rates you provide. Vision-image charges may use provider-specific image pricing, so treat that estimate according to the rates you configured.

The sample <code>.env.example</code> also contains Hugging Face and CLIP endpoint variables from an earlier design. The main app's current embeddings run locally; it does not read those variables. The separate <code>clip_endpoint/</code> service is not part of the main PDF-question answering path.

Changing the chunk size or embedding model changes the contents/meaning of the index; reprocess the PDFs afterward. If the optional evaluation runner has cached retrieval, clear that cache after reindexing or changing retrieval settings.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| <code>uv</code> tries to build a missing Python module | Run <code>uv sync</code> from the repository root and confirm <code>pyproject.toml</code> contains <code>[tool.uv]</code> with <code>package = false</code>. Then rerun with <code>uv run streamlit run app.py</code>. No manual virtual-environment activation is needed. |
| <code>GROQ_API_KEY is missing</code> | Check that a root-level <code>.env</code> exists and contains <code>GROQ_API_KEY=...</code>. Restart the app after editing it. |
| Provider reports an unknown model or rejects the request | Check the configured model IDs and your Groq account access/limits. Provider availability and rate limits can change. |
| Groq returns HTTP 413 / input-token limit | Vision context/history and images are bounded in <code>src/clients.py</code>, but image tokens still vary. Try a shorter, focused question. For a persistent error, reduce the vision context/history limits in that file or send only one retrieved image. |
| Visual question says no page image is available | Process the PDF in this checkout first. Verify that its extracted page image exists under <code>data/extracted_images/</code>; after cloning, the local index and image files must be rebuilt. |
| An indexed PDF gives no useful text | It may be scanned or have a broken text layer. OCR is not implemented; use a PDF with embedded text or add OCR to the ingestion pipeline. |
| Chat uses the rule router instead of XGBoost | Install XGBoost with <code>uv pip install xgboost</code>. The app falls back to rules if XGBoost cannot load. The committed model is trained on synthetic examples, so using it demonstrates wiring, not validated route quality. |
| First startup or indexing takes a long time | MiniLM and CLIP are downloaded the first time they are needed and loaded on CPU. Allow the downloads to finish and check available disk space. |
| Retrieved page images are missing on another computer | PDFs, rendered images, and Chroma data are local and Git-ignored. Upload and process those PDFs on that computer to rebuild the index. |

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
