"""
Audio Processor – medical audio analysis pipeline.

Capabilities:

* **Transcription** – speech-to-text via OpenAI Whisper (local model).
* **Audio extraction** – pull the audio track from a video file via
  FFmpeg / moviepy.

.. note::

   Whisper model loading is deferred to first call (downloads ~140 MB
   for the ``base`` model).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class AudioProcessor:
    """Medical audio analysis pipeline."""

    def __init__(self, *, whisper_model: str = "base") -> None:
        self._whisper_model_name = whisper_model
        self._whisper: Any = None
        logger.info("audio_processor_init", model=whisper_model)

    # -- Lazy Whisper loading ----------------------------------------------

    def _load_whisper(self) -> Any:
        if self._whisper is None:
            try:
                import whisper

                self._whisper = whisper.load_model(self._whisper_model_name)
                logger.info(
                    "whisper_loaded", model=self._whisper_model_name
                )
            except ImportError:
                raise ImportError(
                    "openai-whisper is required for audio transcription. "
                    "Install with: pip install openai-whisper"
                )
        return self._whisper

    # -- Transcription -----------------------------------------------------

    def transcribe(self, audio_path: str) -> str:
        """Transcribe *audio_path* to text using Whisper.

        Parameters
        ----------
        audio_path:
            Path to an audio file (WAV, MP3, FLAC, etc.).

        Returns
        -------
        str
            Transcribed text.
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        model = self._load_whisper()
        result = model.transcribe(str(path))
        text: str = result.get("text", "").strip()
        logger.info(
            "transcription_done",
            file=path.name,
            length=len(text),
        )
        return text

    # -- Audio extraction from video ---------------------------------------

    @staticmethod
    def extract_audio_from_video(
        video_path: str,
        *,
        output_path: str | None = None,
    ) -> str:
        """Extract the audio track from a video file.

        Uses ``moviepy`` if available, otherwise falls back to a
        ``ffmpeg`` subprocess call.

        Parameters
        ----------
        video_path:
            Path to the video file.
        output_path:
            Where to write the WAV.  Defaults to
            ``<video_name>_audio.wav`` next to the video.

        Returns
        -------
        str
            Path to the extracted WAV file.
        """
        vp = Path(video_path)
        if not vp.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        out = Path(output_path) if output_path else vp.with_name(
            f"{vp.stem}_audio.wav"
        )

        # Try moviepy first
        try:
            from moviepy.editor import VideoFileClip

            clip = VideoFileClip(str(vp))
            clip.audio.write_audiofile(str(out), logger=None)  # type: ignore[union-attr]
            clip.close()
            logger.info("audio_extracted_moviepy", output=str(out))
            return str(out)
        except ImportError:
            pass

        # Fallback: ffmpeg subprocess
        import subprocess

        cmd = [
            "ffmpeg", "-y", "-i", str(vp),
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1",
            str(out),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            logger.info("audio_extracted_ffmpeg", output=str(out))
            return str(out)
        except FileNotFoundError:
            raise RuntimeError(
                "Neither moviepy nor ffmpeg is available. "
                "Install one of them for audio extraction."
            )
