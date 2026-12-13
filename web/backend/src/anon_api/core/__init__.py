"""Modelo 2: SD 1.5 Inpainting + ControlNet OpenPose + filtro ArcFace + color Lab"""
from .config import BASELINES, Config
from .faces import FaceTools, describe, likely_minors
from .pipeline import Anonymizer

__all__ = ["BASELINES", "Config", "FaceTools", "Anonymizer", "describe", "likely_minors"]
