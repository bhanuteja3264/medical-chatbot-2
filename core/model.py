"""
Medical LLM Loader – multi-backend.

Provides a LangChain-compatible LLM that tries, in order:

1. **HuggingFace Inference API** (serverless) with ``MEDGEMMA_MODEL_ID``
   → fastest, no download, free tier.
2. **HuggingFace Inference API** with a fallback open model
   (``Qwen/Qwen2.5-72B-Instruct``) → guaranteed availability.
3. **Local MedGemma** (``AutoModelForCausalLM``) → requires ~8 GB download,
   slow on CPU.

Usage
-----
::

    from core.model import load_llm
    llm = load_llm()
    print(llm.invoke("What is sepsis?"))

Environment variables
~~~~~~~~~~~~~~~~~~~~~
``MEDGEMMA_MODEL_ID`` – Preferred model (default: ``google/medgemma-1.5-4b-it``).
``FALLBACK_MODEL_ID`` – API fallback (default: ``Qwen/Qwen2.5-72B-Instruct``).
``HF_TOKEN`` – HuggingFace access token.
``TORCH_DEVICE`` – ``"cuda"`` or ``"cpu"`` (only for local backend).
``LLM_BACKEND`` – ``"api"`` (default) or ``"local"``.
"""

from __future__ import annotations

import functools
import hashlib
import os
from typing import Any

import structlog

from core.config import HF_TOKEN, MEDGEMMA_MODEL_ID, TORCH_DEVICE, FALLBACK_MODEL_ID, LLM_BACKEND

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Resilience primitives (circuit breaker + concurrency limiter)
# ---------------------------------------------------------------------------
from core.resilience import CircuitBreaker, ConcurrencyLimiter

_llm_circuit = CircuitBreaker(
    "llm_inference",
    failure_threshold=int(os.getenv("LLM_CB_FAILURE_THRESHOLD", "5")),
    recovery_timeout=float(os.getenv("LLM_CB_RECOVERY_SECONDS", "30")),
)

_llm_semaphore: ConcurrencyLimiter | None = None


def _get_llm_semaphore() -> ConcurrencyLimiter:
    """Lazy-init to avoid event-loop issues at module level."""
    global _llm_semaphore
    if _llm_semaphore is None:
        from core.config import LLM_MAX_CONCURRENT, LLM_MAX_WAITERS
        _llm_semaphore = ConcurrencyLimiter(
            "llm_concurrent",
            max_concurrent=LLM_MAX_CONCURRENT,
            max_waiters=LLM_MAX_WAITERS,
        )
    return _llm_semaphore

# Clinical system prompt shared across backends
CLINICAL_SYSTEM_PROMPT = (
    "You are a clinical AI assistant trained on MIMIC-IV hospital data. "
    "Provide evidence-based, educational medical information. "
    "Reason step-by-step. Cite ICD-10 codes and SNOMED concepts when relevant. "
    "Always include a disclaimer that this is for educational purposes only "
    "and not a substitute for professional medical advice."
)


# ---------------------------------------------------------------------------
# LangChain-compatible wrapper for HF Inference API
# ---------------------------------------------------------------------------

class HFInferenceAPILLM:
    """LangChain-compatible LLM wrapper around ``huggingface_hub.InferenceClient``.

    Implements ``.invoke(prompt)`` so it can drop into LangChain chains
    and agents exactly like ``HuggingFacePipeline``.
    """

    def __init__(
        self,
        model_id: str,
        token: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
        system_prompt: str = CLINICAL_SYSTEM_PROMPT,
        fallback_model_id: str | None = None,
    ) -> None:
        from huggingface_hub import InferenceClient
        self.model_id = model_id
        self.client = InferenceClient(token=token)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self._model_type = "inference_api"
        self._fallback_model_id = fallback_model_id
        self._using_fallback = False

    def _call_model(self, model_id: str, messages: list[dict], **kwargs: Any) -> str:
        """Call a specific model and return response text."""
        response = self.client.chat_completion(
            model=model_id,
            messages=messages,
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or ""

    def invoke(self, prompt: str, **kwargs: Any) -> str:
        """Send prompt to HF Inference API and return the response text.

        If the primary model fails and a fallback is configured, automatically
        retries with the fallback model (e.g. Qwen when MedGemma is unavailable).
        """
        # --- Circuit breaker: fail fast if LLM is known-broken ---
        _llm_circuit.raise_if_open()

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        # If already switched to fallback, go directly there
        active_model = self._fallback_model_id if self._using_fallback else self.model_id

        try:
            text = self._call_model(active_model, messages)
            _llm_circuit.record_success()
            logger.info(
                "llm_api_invoke_done",
                model=active_model,
                response_len=len(text),
            )
            return text
        except Exception as exc:
            logger.warning("llm_api_invoke_error", model=active_model, error=str(exc))

            # --- Runtime fallback: try alternate model if available ---
            if self._fallback_model_id and not self._using_fallback:
                logger.info(
                    "llm_runtime_fallback",
                    failed_model=self.model_id,
                    fallback_model=self._fallback_model_id,
                )
                try:
                    text = self._call_model(self._fallback_model_id, messages)
                    self._using_fallback = True  # stick to fallback for future calls
                    _llm_circuit.record_success()
                    logger.info(
                        "llm_api_invoke_done",
                        model=self._fallback_model_id,
                        response_len=len(text),
                        note="runtime_fallback",
                    )
                    return text
                except Exception as fb_exc:
                    logger.warning(
                        "llm_fallback_also_failed",
                        model=self._fallback_model_id,
                        error=str(fb_exc),
                    )

            _llm_circuit.record_failure()
            raise

    async def ainvoke(self, prompt: str, **kwargs: Any) -> str:
        """Async wrapper — runs blocking invoke in a thread with timeout + concurrency limit."""
        import asyncio
        from core.config import LLM_TIMEOUT_SECONDS

        sem = _get_llm_semaphore()
        async with sem:
            loop = asyncio.get_running_loop()
            return await asyncio.wait_for(
                loop.run_in_executor(None, lambda: self.invoke(prompt, **kwargs)),
                timeout=LLM_TIMEOUT_SECONDS,
            )

    def __repr__(self) -> str:
        return f"HFInferenceAPILLM(model={self.model_id!r})"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def load_llm(
    *,
    model_id: str | None = None,
    hf_token: str | None = None,
    device: str | None = None,
    max_new_tokens: int = 1024,
    temperature: float = 0.3,
    backend: str | None = None,
) -> Any:
    """Load a clinical LLM using the best available backend.

    Tries, in order:
    1. HF Inference API with ``MEDGEMMA_MODEL_ID``
    2. HF Inference API with ``FALLBACK_MODEL_ID``
    3. Local model loading via Transformers (if ``backend="local"``)

    Returns
    -------
    HFInferenceAPILLM or HuggingFacePipeline
        An object with ``.invoke(prompt) -> str`` method.
    """
    _model_id = model_id or MEDGEMMA_MODEL_ID
    _token = hf_token or HF_TOKEN
    _device = device or TORCH_DEVICE
    _backend = backend or LLM_BACKEND

    # --- Backend: API (default, recommended) ---
    if _backend == "api":
        # Create client with primary model + runtime fallback to alternate
        try:
            fallback = FALLBACK_MODEL_ID if _model_id != FALLBACK_MODEL_ID else None
            llm = HFInferenceAPILLM(
                model_id=_model_id,
                token=_token,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                fallback_model_id=fallback,
            )
            logger.info("llm_loaded", backend="api", model=_model_id)
            return llm
        except Exception as exc:
            logger.warning(
                "llm_api_model_unavailable",
                model=_model_id,
                error=str(exc),
            )

        logger.warning("llm_all_api_models_failed_falling_back_to_local")
        # Fall through to local loading

    # --- Backend: Local model loading ---
    return _load_local_model(_model_id, _token, _device, max_new_tokens, temperature)


def _load_local_model(
    model_id: str,
    token: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
) -> Any:
    """Load model locally via Transformers + LangChain pipeline."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        pipeline as hf_pipeline,
    )
    from langchain_huggingface import HuggingFacePipeline

    logger.info("local_model_load_start", model_id=model_id, device=device)

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)

    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device != "cpu" else None,
        trust_remote_code=True,
        token=token,
    )

    pipe = hf_pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    logger.info("local_model_load_done", model_id=model_id)
    return llm


# Backward-compatible alias
load_medgemma = load_llm


# ---------------------------------------------------------------------------
# LoRA fine-tuning helper (placeholder – expand in fine-tuning step)
# ---------------------------------------------------------------------------


def prepare_lora_config() -> Any:
    """Return a PEFT ``LoraConfig`` suitable for MedGemma fine-tuning.

    This is a **placeholder** configuration.  Adjust ``r``, ``lora_alpha``,
    and ``target_modules`` once we profile the model's attention layers.

    Returns
    -------
    LoraConfig
    """
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
