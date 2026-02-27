"""Multimodal processing subsystem – image, video, audio, wearable sensors."""

from multimodal.image_processor import ImageProcessor
from multimodal.video_processor import VideoProcessor
from multimodal.audio_processor import AudioProcessor
from multimodal.wearable_processor import WearableSensorProcessor

__all__ = [
    "ImageProcessor",
    "VideoProcessor",
    "AudioProcessor",
    "WearableSensorProcessor",
]