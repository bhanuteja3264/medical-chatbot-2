"""
Video Processor – medical video analysis pipeline.

Capabilities:

* **Frame extraction** – sample frames at a configurable FPS using
  OpenCV.
* **Temporal encoding** – placeholder for ``memvid`` from ``deps/``.
* **Biomedical VQA** – placeholder for ``OpenBiomedVid`` from ``deps/``.

.. note::

   Actual model loading is deferred.  ``memvid`` and
   ``OpenBiomedVid`` integrations are stub-ready — swap in once those
   repos expose importable APIs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class VideoProcessor:
    """Medical video analysis pipeline."""

    def __init__(self) -> None:
        self._cv2: Any = None

        # -- OpenBiomedVid adapter (optional) -----------------------------
        self._obv: Any = None
        try:
            from integrations.adapters import OpenBiomedVidAdapter
            adapter = OpenBiomedVidAdapter()
            if adapter.available:
                self._obv = adapter
        except Exception:
            pass

        logger.info(
            "video_processor_init",
            openbiomedvid=self._obv is not None,
        )

    # -- Lazy OpenCV import -----------------------------------------------

    @property
    def cv2(self) -> Any:
        if self._cv2 is None:
            try:
                import cv2

                self._cv2 = cv2
            except ImportError:
                raise ImportError(
                    "opencv-python is required for video processing. "
                    "Install with: pip install opencv-python"
                )
        return self._cv2

    # -- Frame extraction -------------------------------------------------

    def extract_frames(
        self,
        video_path: str,
        *,
        fps: int = 1,
    ) -> list[np.ndarray]:
        """Extract frames from *video_path* at *fps* frames per second.

        Parameters
        ----------
        video_path:
            Path to a video file (MP4, AVI, etc.).
        fps:
            Frames per second to sample (1 = one frame per second).

        Returns
        -------
        list[np.ndarray]
            List of ``(H, W, 3)`` BGR frames.
        """
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = self.cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        video_fps = cap.get(self.cv2.CAP_PROP_FPS) or 30.0
        interval = max(1, int(video_fps / fps))

        frames: list[np.ndarray] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % interval == 0:
                frames.append(frame)
            frame_idx += 1

        cap.release()
        logger.info(
            "frames_extracted",
            video=str(path.name),
            total_frames=frame_idx,
            sampled=len(frames),
            fps=fps,
        )
        return frames

    # -- Temporal encoding (memvid placeholder) ---------------------------

    @staticmethod
    def encode_temporal(frames: list[np.ndarray]) -> np.ndarray:
        """Encode a sequence of frames into a temporal embedding.

        This is a **placeholder** that returns the mean pixel value per
        frame.  Replace with ``memvid`` from ``deps/memvid`` for a
        real temporal encoder.
        """
        if not frames:
            return np.array([])

        # Placeholder: compute mean RGB per frame → (N, 3)
        embeddings = np.array(
            [f.mean(axis=(0, 1)) for f in frames], dtype=np.float32
        )
        logger.debug("temporal_encode_placeholder", shape=embeddings.shape)
        return embeddings

    # -- Biomedical VQA (OpenBiomedVid placeholder) -----------------------

    def biomedical_qa(self, video_path: str, question: str) -> str:
        """Answer *question* about a biomedical video.

        Uses OpenBiomedVid (Qwen2-VL) when available, otherwise falls
        back to frame statistics.
        """
        # -- Try OpenBiomedVid adapter first ------------------------------
        if self._obv is not None:
            try:
                answer = self._obv.video_qa(video_path, question)
                if answer and not answer.startswith("[OpenBiomedVid unavailable"):
                    return answer
            except Exception as exc:
                logger.warning("openbiomedvid_qa_error", error=str(exc))

        # -- Fallback: frame statistics -----------------------------------
        frames = self.extract_frames(video_path, fps=1)
        n = len(frames)
        h, w = (frames[0].shape[:2]) if frames else (0, 0)

        logger.info(
            "biomedical_qa_fallback",
            question=question[:80],
            n_frames=n,
        )

        return (
            f"[Video QA fallback] Extracted {n} frames ({w}×{h}) from "
            f"'{Path(video_path).name}'. "
            f"Question: '{question}'. "
            f"Install OpenBiomedVid dependencies for full video QA. "
            f"See deps/OpenBiomedVid."
        )
