"""Nucleo del anonimizador

- Modelo 2 (pipeline.py, generator.py): SD 1.5 Inpainting + ControlNet OpenPose + filtro ArcFace + color Lab
- Modelo 1 (model1.py): Blended Latent Diffusion con SD 1.5 + ControlNet MediaPipe Face
"""
from .config import BASELINES, Config
from .faces import FaceTools, describe, likely_minors
from .pipeline import Anonymizer

__all__ = ["BASELINES", "Config", "FaceTools", "Anonymizer", "describe", "likely_minors"]
