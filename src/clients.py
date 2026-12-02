
import os
import io
import base64
import time
from dataclasses import dataclass
import torch

from PIL import Image
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

from config import MAX_IMAGE_SIZE, GROQ_API_KEY, GROQ_TEXT_MODEL, GROQ_VISION_MODEL

load_dotenv()

groq_client = None

# Vision requests include image tokens in addition to their text prompt. Keep
# retrieved text and prior turns compact so requests stay under Groq's ITPM cap.
MAX_VISION_CONTEXT_CHARS = 4000
MAX_VISION_HISTORY_CHARS = 1000


# --------------------------------------------------
# GROQ VLM CLIENT
# --------------------------------------------------

def get_groq_client():
    global groq_client

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if groq_client is None:
        groq_client = Groq(
            api_key=GROQ_API_KEY,
            timeout=90.0,
            max_retries=1
        )

    return groq_client


# --------------------------------------------------
# MINILM TEXT EMBEDDINGS
# --------------------------------------------------

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


def embed_texts(texts):
    if not texts:
        return []

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings.tolist()


# --------------------------------------------------
# CLIP IMAGE EMBEDDINGS
# --------------------------------------------------

clip_model_name = "openai/clip-vit-base-patch32"

clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
clip_model = CLIPModel.from_pretrained(clip_model_name)

clip_model.to("cpu")
clip_model.eval()


def embed_clip_image(image_path):
    image = Image.open(image_path).convert("RGB")

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)

    if not isinstance(features, torch.Tensor):
        features = features.pooler_output

    features = features / features.norm(dim=-1, keepdim=True)

    return features[0].cpu().numpy().tolist()


def embed_clip_text(text):
    inputs = clip_processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)

    if not isinstance(features, torch.Tensor):
        features = features.pooler_output

    features = features / features.norm(dim=-1, keepdim=True)

    return features[0].cpu().numpy().tolist()


# --------------------------------------------------
# IMAGE LOADING
# --------------------------------------------------

def load_images(image_paths):
    images = []

    for path in image_paths:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE))
                images.append(image.copy())

        except (OSError, ValueError):
            continue

    return images


def image_to_base64(image):
    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=80,
        optimize=True
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# --------------------------------------------------
# GROQ VLM IMAGE ANALYSIS
# --------------------------------------------------

def describe_image_with_vlm(image_path, prompt=None):
    client = get_groq_client()

    prompt = prompt or (
        "Analyze this research paper page. Describe its figures, "
        "charts, diagrams, tables, labels, axes, trends and relationships. "
        "Do not invent unreadable values."
    )

    images = load_images([image_path])

    if not images:
        return "Unable to load the PDF page image."

    image_b64 = image_to_base64(images[0])

    response = client.chat.completions.create(
        model=GROQ_VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    }
                ]
            }
        ],
        reasoning_effort="none",
        max_completion_tokens=1200
    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("Groq returned an empty visual description.")

    return answer.strip()


# --------------------------------------------------
# GROQ ANSWER GENERATION
# --------------------------------------------------

@dataclass
class GenerationResult:
    answer: str
    model: str
    latency_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None


def _cost_estimate(model, prompt_tokens, completion_tokens):
    """Estimate cost only when the user supplies per-million token pricing."""
    if prompt_tokens is None or completion_tokens is None:
        return None
    prefix = "GROQ_VISION" if model == GROQ_VISION_MODEL else "GROQ_TEXT"
    input_rate = os.getenv(f"{prefix}_INPUT_USD_PER_MILLION")
    output_rate = os.getenv(f"{prefix}_OUTPUT_USD_PER_MILLION")
    if input_rate is None or output_rate is None:
        return None
    try:
        return (prompt_tokens * float(input_rate) + completion_tokens * float(output_rate)) / 1_000_000
    except ValueError:
        return None


def _answer_prompt(question, context, history):
    return (
        "You are an expert multimodal research paper assistant.\n"
        "Answer using the retrieved research evidence supplied in this request. "
        "Use attached page images when present; otherwise rely on retrieved text only.\n\n"
        "Writing and formatting requirements:\n"
        "- Do not add an executive summary, a one-line overview, or a 'bottom line' unless the user asks for one. Start by explaining the subject directly.\n"
        "- Give a complete, detailed explanation that answers every part of the question. Do not omit mechanisms or important steps just to be brief.\n"
        "- Organize multi-part answers with descriptive Markdown headings (##). Explain what each component is, how it works, and how it relates to the other components.\n"
        "- Use numbered steps for a sequence and bullets for related components or properties. Bold the name of each component, then explain it in full sentences.\n"
        "- Define technical terms when they first appear. Avoid terse label-dash fragments and avoid repeating the same explanation.\n"
        "- Put equations on their own display-math line when useful, then explain the variables and meaning in plain language.\n\n"
        "Evidence and citations:\n"
        "- Say clearly when the retrieved evidence does not answer part of the question.\n"
        "- Cite factual claims using exactly this style: [filename.pdf, p. 3]. Use only filenames and page numbers present in the retrieved evidence.\n"
        "- Never invent facts, values, sources, page numbers, or citations.\n"
        "- Use conversation history for follow-up questions, but treat retrieved paper evidence as the source of truth.\n\n"
        f"Conversation history:\n{history}\n\nRetrieved evidence:\n{context}\n\nQuestion:\n{question}"
    )


def _limit_prompt_text(text, limit, *, keep_end=False):
    """Bound optional prompt text while preserving the most useful portion."""
    text = text or ""
    if len(text) <= limit:
        return text
    if keep_end:
        return "[Earlier conversation omitted]\n" + text[-limit:]
    return text[:limit] + "\n[Additional retrieved evidence omitted to fit the vision model limit.]"


def generate_answer(question, context, history="", model=None):
    client = get_groq_client()
    model = model or GROQ_TEXT_MODEL

    prompt = _answer_prompt(question, context, history)

    start_time = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=2500
    )
    return _generation_result(response, model, time.perf_counter() - start_time)


def generate_vision_answer(question, context, image_paths, history=""):
    client = get_groq_client()
    existing_paths = [path for path in image_paths if path and os.path.isfile(path)]
    if not existing_paths:
        raise FileNotFoundError("Visual evidence is required, but no retrieved page image is available.")
    images = load_images(existing_paths)
    if not images:
        raise ValueError("Visual evidence is required, but retrieved page images could not be opened.")
    # Keep the top-ranked evidence and latest turns. Images also consume input
    # tokens, so sending the full text-RAG context can exceed Groq's ITPM limit.
    vision_context = _limit_prompt_text(context, MAX_VISION_CONTEXT_CHARS)
    vision_history = _limit_prompt_text(
        history, MAX_VISION_HISTORY_CHARS, keep_end=True
    )
    prompt = _answer_prompt(question, vision_context, vision_history)
    input_content = [{"type": "text", "text": prompt}]
    for image in images[:2]:
        image_b64 = image_to_base64(image)

        input_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{image_b64}"
            }
        })

    start_time = time.perf_counter()
    response = client.chat.completions.create(
        model=GROQ_VISION_MODEL,
        messages=[{"role": "user", "content": input_content}],
        max_completion_tokens=2500
    )
    return _generation_result(response, GROQ_VISION_MODEL, time.perf_counter() - start_time)


def _generation_result(response, model, elapsed):
    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("Groq returned an empty answer. Check the configured model ID and API response.")
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    return GenerationResult(
        answer=answer.strip(), model=model, latency_seconds=elapsed,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        estimated_cost_usd=_cost_estimate(model, prompt_tokens, completion_tokens)
    )
