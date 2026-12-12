"""Parametros del anonimizador"""
import os
from dataclasses import dataclass

# Modelos preentrenados de Hugging Face (se prueban en este orden)
# Se pueden cambiar con las variables de entorno ANON_INPAINT_MODEL y ANON_CONTROLNET_MODEL
INPAINT_MODELS = tuple(m for m in (
    os.environ.get("ANON_INPAINT_MODEL"),
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "runwayml/stable-diffusion-inpainting",
) if m)
CONTROLNET_MODEL = os.environ.get("ANON_CONTROLNET_MODEL", "lllyasviel/control_v11p_sd15_openpose")

PROMPT_NEGATIVO = (
    "cartoon, illustration, painting, drawing, anime, 3d render, cgi, deformed, "
    "distorted, disfigured, asymmetric eyes, extra eyes, bad anatomy, blurry, "
    "lowres, watermark, text, logo, sunglasses, mask"
)


@dataclass(frozen=True)
class Config:
    # Generacion (Stable Diffusion Inpainting)
    size: int = 512                 # Lado del recorte que ve Stable Diffusion
    steps: int = 30                 # Pasos del muestreador
    guidance: float = 7.0           # Classifier-free guidance
    control_scale: float = 0.9      # Peso del ControlNet OpenPose
    seed: int = 0

    # Componentes activos del modelo
    use_attributes: bool = True     # Prompt con edad y genero
    use_controlnet: bool = True     # Conserva pose y expresion con 68 landmarks
    use_identity_check: bool = True # Filtro selectivo: 1 candidata inicial y rondas extra solo si falla
    use_color_fix: bool = True      # Ajuste de tono en espacio Lab con el exterior
    n_candidates: int = 4           # Candidatas por ronda extra si la primera no cumple el umbral
    max_rounds: int = 2             # Rondas extra maximas si ninguna candidata baja del umbral
    id_threshold: float = 0.30      # Similitud ArcFace maxima admitida

    # Recorte y mascara (en unidades de altura facial)
    crop_scale: float = 2.2         # El recorte mide 2.2 veces la cara
    forehead: float = 0.45          # Subida sobre las cejas para cubrir la frente
    mask_dilate: float = 0.06
    feather: float = 0.07

    # Transparencia (AI Act, art. 50)
    label: bool = True


BASELINES = ("emborronado", "pixelado", "emoji")
