"""Classical photo and video enhancement in the LAB luminance channel."""
from .analyze import Diagnosis, diagnose
from .config import PRESETS, EnhancerConfig
from .image_io import ImageError, Photo, encode_photo, enhance_photo, read_photo
from .pipeline import STAGES, FrameResult, VideoEnhancer, enhance_image
from .temporal import TemporalStabilizer, Tone
from .video_io import VideoError, VideoResult, probe, process_video

__version__ = "2.0.0"
__all__ = [
    "PRESETS", "STAGES", "Diagnosis", "EnhancerConfig", "FrameResult", "ImageError", "Photo",
    "TemporalStabilizer", "Tone", "VideoEnhancer", "VideoError", "VideoResult", "diagnose",
    "encode_photo", "enhance_image", "enhance_photo", "probe", "process_video", "read_photo",
]
