"""
Image Processor – medical image analysis pipeline.

Capabilities:

* **Pre-processing** – normalise, resize, and convert medical images
  (X-ray, CT slices, scanned forms) via Pillow / OpenCV.
* **OCR** – extract text from scanned medical documents (Tesseract).
* **Visual QA** – answer free-form questions about an image
  (placeholder for mPLUG-DocOwl / MedGemma multimodal).

.. note::

   Heavy model loading is deferred to first call.  The
   ``deps/pixels`` and ``deps/mPLUG-DocOwl`` integrations are
   placeholder-ready — swap in once those repos provide installable
   packages.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import structlog
from PIL import Image

logger = structlog.get_logger(__name__)


class ImageProcessor:
    """Medical image analysis pipeline."""

    def __init__(self) -> None:
        self._ocr_available: bool | None = None
        self._vqa_model: Any = None

        # -- DocOwl adapter (optional) ------------------------------------
        self._docowl: Any = None
        try:
            from integrations.adapters import DocOwlAdapter
            adapter = DocOwlAdapter()
            if adapter.available:
                self._docowl = adapter
        except Exception:
            pass

        # -- Pixels DICOM adapter (optional) ------------------------------
        self._pixels: Any = None
        try:
            from integrations.adapters import PixelsAdapter
            adapter = PixelsAdapter()
            if adapter.available:
                self._pixels = adapter
        except Exception:
            pass

        logger.info(
            "image_processor_init",
            docowl=self._docowl is not None,
            pixels=self._pixels is not None,
        )

    # -- Pre-processing ---------------------------------------------------

    @staticmethod
    def preprocess(
        image_bytes: bytes,
        *,
        target_size: tuple[int, int] = (512, 512),
    ) -> np.ndarray:
        """Decode, resize, and normalise an image.

        Parameters
        ----------
        image_bytes:
            Raw image bytes (PNG, JPEG, DICOM export, etc.).
        target_size:
            ``(width, height)`` to resize to.

        Returns
        -------
        np.ndarray
            ``(H, W, C)`` uint8 array, RGB.
        """
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize(target_size, Image.LANCZOS)
        return np.array(img, dtype=np.uint8)

    # -- OCR (Text extraction) -------------------------------------------

    def extract_text(self, image: np.ndarray | bytes) -> str:
        """Run OCR on *image* and return extracted text.

        Falls back to a no-op message if Tesseract is not installed.

        Parameters
        ----------
        image:
            Either a numpy array or raw bytes.  If bytes, will be
            pre-processed first.
        """
        if isinstance(image, bytes):
            image = self.preprocess(image)

        if self._ocr_available is None:
            try:
                import pytesseract  # noqa: F401

                self._ocr_available = True
            except ImportError:
                self._ocr_available = False
                logger.warning(
                    "ocr_unavailable",
                    reason="pytesseract not installed or Tesseract binary missing",
                )

        if not self._ocr_available:
            return "[OCR unavailable – install pytesseract and Tesseract-OCR]"

        import pytesseract

        pil_img = Image.fromarray(image)
        text: str = pytesseract.image_to_string(pil_img)
        logger.debug("ocr_done", length=len(text))
        return text.strip()

    # -- Visual QA (placeholder for mPLUG-DocOwl / MedGemma) -------------

    def understand(self, image: np.ndarray | bytes, question: str) -> str:
        """Answer *question* about *image*.

        Uses DocOwl (mPLUG-DocOwl) when available, otherwise falls back
        to basic dimensions + OCR.
        """
        # -- Try DocOwl adapter first -------------------------------------
        if self._docowl is not None and isinstance(image, bytes):
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    from PIL import Image as PILImage
                    pil_img = PILImage.open(io.BytesIO(image))
                    pil_img.save(tmp.name)
                    answer = self._docowl.document_qa(tmp.name, question)
                    if answer and not answer.startswith("[DocOwl unavailable"):
                        return answer
            except Exception as exc:
                logger.debug("docowl_understand_error", error=str(exc))

        if isinstance(image, bytes):
            image = self.preprocess(image)

        h, w = image.shape[:2]
        channels = image.shape[2] if image.ndim == 3 else 1

        logger.info(
            "vqa_fallback",
            question=question[:80],
            shape=(h, w, channels),
        )

        return (
            f"[VQA fallback] Image is {w}×{h} with {channels} channel(s). "
            f"Question: '{question}'. "
            f"Install mPLUG-DocOwl / MedGemma for full visual understanding."
        )

    def extract_dicom_metadata(self, dicom_path: str) -> dict:
        """Extract metadata from a DICOM file using Pixels adapter."""
        if self._pixels is not None:
            return self._pixels.extract_metadata(dicom_path)
        return {"error": "Pixels adapter not available. Install pydicom."}
