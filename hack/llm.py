from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

try:
    from ibm_watsonx_ai import Credentials
    from ibm_watsonx_ai.foundation_models import Model
except Exception as exc:  # pylint: disable=broad-except
    # Defer import errors until runtime when used
    Credentials = None  # type: ignore
    Model = None  # type: ignore

from pdf_processing import Chunk


DEFAULT_MODEL_ID = os.environ.get("WATSONX_MODEL_ID", "mistralai/mixtral-8x7b-instruct-v01")


def ensure_watsonx_env(check_only: bool = False) -> Tuple[bool, List[str]]:
    """Check required environment variables for IBM watsonx access.

    Returns (ok, missing_keys)
    """
    load_dotenv(override=False)
    required = ["WATSONX_API_KEY", "WATSONX_PROJECT_ID"]
    # At least one of URL or REGION is needed. Prefer URL.
    if not os.environ.get("WATSONX_URL") and not os.environ.get("WATSONX_REGION"):
        required.extend(["WATSONX_URL or WATSONX_REGION"])  # sentinel for UI message

    missing: List[str] = []
    for key in ["WATSONX_API_KEY", "WATSONX_PROJECT_ID"]:
        if not os.environ.get(key):
            missing.append(key)
    if not os.environ.get("WATSONX_URL") and not os.environ.get("WATSONX_REGION"):
        missing.append("WATSONX_URL or WATSONX_REGION")

    ok = len(missing) == 0
    return ok, missing


def _get_credentials() -> Credentials:
    if Credentials is None:
        raise ImportError("ibm-watsonx-ai package is not installed. Please install dependencies from requirements.txt")

    api_key = os.environ.get("WATSONX_API_KEY")
    url = os.environ.get("WATSONX_URL")
    region = os.environ.get("WATSONX_REGION")
    if not api_key:
        raise EnvironmentError("Missing WATSONX_API_KEY in environment/.env")
    if not url and not region:
        raise EnvironmentError("Provide either WATSONX_URL or WATSONX_REGION in environment/.env")

    if url:
        creds = Credentials(api_key=api_key, url=url)
    else:
        creds = Credentials(api_key=api_key, region=region)  # type: ignore[arg-type]
    return creds


def _get_model(model_id: str | None = None, params: Dict[str, Any] | None = None) -> Model:
    if Model is None:
        raise ImportError("ibm-watsonx-ai package is not installed. Please install dependencies from requirements.txt")
    creds = _get_credentials()
    project_id = os.environ.get("WATSONX_PROJECT_ID")
    if not project_id:
        raise EnvironmentError("Missing WATSONX_PROJECT_ID in environment/.env")
    if model_id is None:
        model_id = DEFAULT_MODEL_ID
    if params is None:
        params = {
            "decoding_method": "greedy",
            "max_new_tokens": 512,
            "temperature": 0.1,
            "repetition_penalty": 1.05,
            "top_p": 1,
            "top_k": 50,
            "stop_sequences": [],
        }
    model = Model(model_id=model_id, params=params, credentials=creds, project_id=project_id)
    return model


def _build_prompt(question: str, retrieved: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("You are StudyMate, an academic assistant. Answer the user's question using ONLY the sources provided. If the answer is not in the sources, say you don't know.")
    lines.append("Cite sources inline using [1], [2], ... based on the numbering below. Keep the answer concise and well-structured.")
    lines.append("")
    lines.append("Sources:")
    for i, item in enumerate(retrieved, start=1):
        chunk: Chunk = item["chunk"]
        lines.append(f"[{i}] Source: {chunk.source_file} | page {chunk.page_number} | chunk {chunk.chunk_index}")
        # Truncate overly long sources to avoid blowing up prompt
        excerpt = chunk.text.strip()
        if len(excerpt) > 1200:
            excerpt = excerpt[:1200] + "..."
        lines.append(excerpt)
        lines.append("")
    lines.append("Question:")
    lines.append(question.strip())
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)


def generate_answer_with_watsonx(
    question: str,
    retrieved: List[Dict[str, Any]],
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Generate an answer using IBM watsonx Mixtral model with provided context.

    Returns (answer_text, used_sources)
    """
    ok, missing = ensure_watsonx_env(check_only=True)
    if not ok:
        raise EnvironmentError("Missing IBM watsonx credentials: " + ", ".join(missing))

    if not retrieved:
        return "I could not find relevant information in the uploaded documents.", []

    prompt = _build_prompt(question, retrieved)
    model_id = os.environ.get("WATSONX_MODEL_ID", DEFAULT_MODEL_ID)
    params = {
        "decoding_method": "greedy",
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "repetition_penalty": 1.05,
        "top_p": 1,
        "stop_sequences": [],
    }
    model = _get_model(model_id=model_id, params=params)

    # Call the model and handle response schemas
    result = model.generate(prompt=prompt)
    answer = _extract_text_from_response(result)
    if not answer:
        answer = "No answer was generated. Please try rephrasing your question."
    return answer, retrieved


def _extract_text_from_response(result: Any) -> str:
    # Expected structure: {"results": [{"generated_text": "..."}]} or similar
    try:
        if isinstance(result, dict):
            results = result.get("results")
            if isinstance(results, list) and results:
                first = results[0]
                if isinstance(first, dict) and "generated_text" in first:
                    return str(first.get("generated_text") or "").strip()
            # Some SDK versions may return {'generated_text': '...'}
            if "generated_text" in result:
                return str(result.get("generated_text") or "").strip()
        # Fallback: string
        if isinstance(result, str):
            return result.strip()
    except Exception:
        pass
    return ""


def generate_answer_with_granite(
    question: str,
    retrieved: List[Dict[str, Any]],
    model_id: str = "ibm-granite/granite-3.1-2b-instruct",
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Generate an answer using a HuggingFace transformers pipeline with IBM Granite.

    Attempts chat-style messages first, falls back to prompt string.
    Returns (answer_text, used_sources)
    """
    if not retrieved:
        return "I could not find relevant information in the uploaded documents.", []

    try:
        # Imported lazily to reduce import time for non-Granite flows
        from transformers import pipeline, AutoTokenizer  # type: ignore
        from huggingface_hub import login as hf_login  # type: ignore
    except Exception as exc:  # pylint: disable=broad-except
        raise ImportError(
            "transformers/huggingface_hub not installed or failed to import. Install dependencies from requirements.txt"
        ) from exc

    # Build messages with sources
    sources_lines: List[str] = []
    for i, item in enumerate(retrieved, start=1):
        chunk: Chunk = item["chunk"]
        excerpt = chunk.text.strip()
        if len(excerpt) > 1200:
            excerpt = excerpt[:1200] + "..."
        sources_lines.append(
            f"[{i}] Source: {chunk.source_file} | page {chunk.page_number} | chunk {chunk.chunk_index}\n{excerpt}"
        )
    sources_block = "\n\n".join(sources_lines)

    system_msg = (
        "You are StudyMate, an academic assistant. Answer the user's question using ONLY the sources provided. "
        "If the answer is not in the sources, say you don't know. Cite sources inline as [1], [2], ... and be concise."
    )
    user_msg = f"Sources:\n{sources_block}\n\nQuestion:\n{question.strip()}\n\nAnswer:"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    # Resolve optional HF token from environment
    hf_token = (
        os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
    )

    # Initialize pipeline. Prefer device_map="auto" if accelerate is available; otherwise, fall back to explicit device.
    import torch  # type: ignore
    chosen_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    # Ensure auth (if provided)
    try:
        if hf_token:
            hf_login(token=hf_token, add_to_git_credential=True)
    except Exception:
        # Ignore login failures; env var may still be picked up by HF Hub
        pass
    try:
        pipe = pipeline(
            task="text-generation",
            model=model_id,
            torch_dtype=chosen_dtype,
            device_map="auto",
            trust_remote_code=True,
            use_auth_token=hf_token,
        )
    except Exception as exc_auto:  # pylint: disable=broad-except
        # Retry without device_map to avoid accelerate requirement
        try:
            device = 0 if torch.cuda.is_available() else -1
            pipe = pipeline(
                task="text-generation",
                model=model_id,
                torch_dtype=chosen_dtype,
                device=device,
                trust_remote_code=True,
                use_auth_token=hf_token,
            )
        except Exception as exc_cpu:  # pylint: disable=broad-except
            raise RuntimeError(
                f"Failed to load Granite model '{model_id}': {exc_cpu}"
            ) from exc_auto

    # Generation kwargs: avoid passing temperature when not sampling
    gen_kwargs = {"max_new_tokens": int(max_new_tokens)}
    if temperature and float(temperature) > 0:
        gen_kwargs.update({"do_sample": True, "temperature": float(temperature)})
    else:
        gen_kwargs.update({"do_sample": False})

    # Try chat-style first
    try:
        outputs = pipe(messages, **gen_kwargs)
        answer = _extract_generated_text(outputs)
        if answer:
            return answer, retrieved
    except Exception:
        # Fall back to prompt string using chat template
        pass

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_auth_token=hf_token, trust_remote_code=True)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback to concatenated plain prompt if template not available
        prompt = f"{system_msg}\n\n{user_msg}"

    try:
        outputs = pipe(prompt, **gen_kwargs)
        answer = _extract_generated_text(outputs)
        if not answer:
            answer = "No answer was generated. Please try rephrasing your question."
        return answer, retrieved
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError(f"Generation failed: {exc}") from exc


def _extract_generated_text(outputs: Any) -> str:
    """Extract generated text from transformers pipeline outputs."""
    try:
        # Common shape: list of dicts with 'generated_text'
        if isinstance(outputs, list) and len(outputs) > 0:
            first = outputs[0]
            if isinstance(first, dict) and "generated_text" in first:
                text = first.get("generated_text")
                if isinstance(text, str):
                    return text.strip()
            # Some pipelines return {'generated_text': [{'content': '...'}]} etc.
            if isinstance(first, dict) and "generated_text" in first and isinstance(first["generated_text"], list):
                parts = first["generated_text"]
                if parts and isinstance(parts[0], dict) and "content" in parts[0]:
                    return str(parts[0]["content"]).strip()
        # If the pipeline returns a string directly
        if isinstance(outputs, str):
            return outputs.strip()
    except Exception:
        pass
    return ""

