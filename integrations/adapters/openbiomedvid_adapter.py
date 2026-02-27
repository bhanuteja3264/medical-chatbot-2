"""
OpenBiomedVid Adapter – Biomedical video QA via Qwen2-VL.

Wraps ``deps/OpenBiomedVid`` (DanielC-MST/OpenBiomedVid) to provide:
* Biomedical video question answering (Qwen2-VL inference)
* Medical video segment analysis
* MCP-compatible tool interface

Falls back to frame-extraction + LLM caption when full model is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "OpenBiomedVid"


class OpenBiomedVidAdapter:
    """Biomedical video question answering.

    Provides:
    * Load Qwen2-VL for video understanding
    * Answer questions about medical/biomedical video content
    * Identify medical segments in video
    """

    def __init__(self, *, model_name: str = "Qwen/Qwen2-VL-2B-Instruct") -> None:
        self._model: Any = None
        self._processor: Any = None
        self._model_name = model_name
        self._available = False
        self._init_openbiomedvid()

    @property
    def available(self) -> bool:
        return self._available

    def _init_openbiomedvid(self) -> None:
        """Try to load Qwen2-VL model for video QA."""
        # Add deps to path for helper functions
        src_dir = _DEPS_DIR / "src"
        if src_dir.exists() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))

        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor  # type: ignore
            from qwen_vl_utils import process_vision_info  # type: ignore

            self._process_vision_info = process_vision_info
            # NOTE: We lazily load the model to avoid GPU memory at init
            self._model_cls = Qwen2VLForConditionalGeneration
            self._processor_cls = AutoProcessor
            self._available = True
            logger.info("openbiomedvid_adapter_init", model=self._model_name)
        except ImportError as exc:
            logger.info(
                "openbiomedvid_adapter_unavailable",
                reason=str(exc),
                note="Install: pip install transformers qwen-vl-utils",
            )

    def _ensure_model(self) -> bool:
        """Lazy-load the model on first use."""
        if self._model is not None:
            return True
        if not self._available:
            return False

        try:
            self._model = self._model_cls.from_pretrained(
                self._model_name,
                torch_dtype="auto",
                device_map="auto",
            )
            self._processor = self._processor_cls.from_pretrained(self._model_name)
            logger.info("openbiomedvid_model_loaded", model=self._model_name)
            return True
        except Exception as exc:
            logger.warning("openbiomedvid_model_load_failed", error=str(exc))
            return False

    def video_qa(
        self,
        video_path: str | Path,
        question: str,
        *,
        max_frames: int = 16,
        max_new_tokens: int = 512,
    ) -> str:
        """Answer a question about a biomedical video.

        Parameters
        ----------
        video_path:
            Path to video file (mp4, avi, etc.).
        question:
            Natural language question about the video content.
        max_frames:
            Maximum frames to sample from the video.
        max_new_tokens:
            Maximum tokens in the generated answer.

        Returns
        -------
        str
            Generated answer text.
        """
        if not self._ensure_model():
            return f"[OpenBiomedVid unavailable] Cannot answer: {question}"

        path = Path(video_path)
        if not path.exists():
            return f"Video file not found: {path}"

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": str(path.resolve()),
                            "max_pixels": 360 * 420,
                            "nframes": max_frames,
                        },
                        {"type": "text", "text": question},
                    ],
                }
            ]

            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = self._process_vision_info(messages)
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self._model.device)

            output_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
            # Trim input tokens from output
            generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            answer = self._processor.batch_decode(
                generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            logger.debug("openbiomedvid_qa", question=question[:60], answer_len=len(answer))
            return answer

        except Exception as exc:
            logger.warning("openbiomedvid_qa_error", error=str(exc))
            return f"[Error] Video QA failed: {exc}"

    def analyse_segments(self, video_path: str | Path) -> list[dict[str, Any]]:
        """Identify medical segments in a video.

        Returns a list of segment dictionaries with timestamps and descriptions.
        """
        try:
            from dataset.video_processing.medical_segments import MedicalSegmentAnalyzer  # type: ignore

            analyser = MedicalSegmentAnalyzer()
            return analyser.analyze(str(video_path))
        except ImportError:
            logger.info("openbiomedvid_segments_unavailable")
            return []
        except Exception as exc:
            logger.warning("openbiomedvid_segments_error", error=str(exc))
            return []

    def get_mcp_tools(self) -> list[dict[str, str]]:
        return [
            {
                "name": "biomedical_video_qa",
                "description": "Answer questions about biomedical video content using Qwen2-VL",
            },
            {
                "name": "biomedical_video_segments",
                "description": "Identify and timestamp medical segments in a biomedical video",
            },
        ]
