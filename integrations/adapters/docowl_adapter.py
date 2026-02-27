"""
DocOwl Adapter – mPLUG-DocOwl document understanding (VQA).

Wraps ``deps/mPLUG-DocOwl`` for document visual question answering.

NOTE: The cloned repo is currently empty (only .git/). This adapter
provides a stub interface that will activate once the repo is populated
or the ``mplug-docowl`` package is installed.

Falls back to OCR + LLM pipeline when the model is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "mPLUG-DocOwl"


class DocOwlAdapter:
    """Document visual question answering via mPLUG-DocOwl.

    Provides:
    * Document image understanding (charts, tables, forms)
    * Visual question answering on medical documents
    * OCR-free document parsing
    """

    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None
        self._available = False
        self._init_docowl()

    @property
    def available(self) -> bool:
        return self._available

    def _init_docowl(self) -> None:
        """Try to load mPLUG-DocOwl model."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            # Check if the repo has actual source code
            src_files = list(_DEPS_DIR.glob("*.py")) + list(_DEPS_DIR.glob("**/*.py"))
            src_files = [f for f in src_files if ".git" not in str(f)]

            if src_files:
                self._available = True
                logger.info("docowl_adapter_init", backend="deps", files=len(src_files))
            else:
                # Model could still be loaded from HuggingFace Hub
                self._model_loader = AutoModelForCausalLM
                self._tokenizer_loader = AutoTokenizer
                self._available = True
                logger.info("docowl_adapter_init", backend="hub")

        except ImportError:
            logger.info(
                "docowl_adapter_unavailable",
                note="mPLUG-DocOwl repo is empty. Re-clone or install transformers.",
            )
            self._available = False

    def document_qa(
        self,
        image_path: str | Path,
        question: str,
    ) -> str:
        """Answer a question about a document image.

        Parameters
        ----------
        image_path:
            Path to document image (PNG, JPG, PDF page).
        question:
            Natural language question about the document.

        Returns
        -------
        str
            Answer extracted from the document.
        """
        if not self._available:
            return self._fallback_ocr_qa(image_path, question)

        path = Path(image_path)
        if not path.exists():
            return f"Image file not found: {path}"

        try:
            # Attempt HuggingFace Hub model load
            if self._model is None:
                self._model = self._model_loader.from_pretrained(
                    "mPLUG/DocOwl-1.5-Omni",
                    torch_dtype="auto",
                    device_map="auto",
                    trust_remote_code=True,
                )
                self._tokenizer = self._tokenizer_loader.from_pretrained(
                    "mPLUG/DocOwl-1.5-Omni",
                    trust_remote_code=True,
                )

            # Run inference
            from PIL import Image  # type: ignore
            img = Image.open(str(path))
            inputs = self._tokenizer(question, img, return_tensors="pt").to(self._model.device)
            outputs = self._model.generate(**inputs, max_new_tokens=256)
            answer = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
            return answer

        except Exception as exc:
            logger.warning("docowl_qa_error", error=str(exc))
            return self._fallback_ocr_qa(image_path, question)

    def _fallback_ocr_qa(self, image_path: str | Path, question: str) -> str:
        """Fallback: basic OCR + text extraction."""
        try:
            from PIL import Image  # type: ignore
            import pytesseract  # type: ignore

            img = Image.open(str(image_path))
            text = pytesseract.image_to_string(img)
            return f"[OCR fallback] Extracted text: {text[:500]}... | Question: {question}"
        except Exception:
            return f"[DocOwl unavailable] Cannot process document for: {question}"

    def get_mcp_tools(self) -> list[dict[str, str]]:
        return [
            {
                "name": "document_qa",
                "description": "Answer questions about document images (charts, tables, forms) using mPLUG-DocOwl",
            },
        ]
