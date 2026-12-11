"""Parámetros del anonimizador.

Cada mejora se puede activar o desactivar por separado. Así la evaluación
compara el pipeline básico con el completo, quitando una mejora cada vez.
"""
import os
from dataclasses import dataclass, replace

# Modelos preentrenados de Hugging Face (se prueban en este orden).
# Se pueden cambiar con las variables de entorno ANON_INPAINT_MODEL y ANON_CONTROLNET_MODEL.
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
    # Generación (Stable Diffusion inpainting)
    size: int = 512                 # lado del recorte que ve Stable Diffusion
    steps: int = 30                 # pasos del muestreador
    guidance: float = 7.0           # classifier-free guidance
    control_scale: float = 0.9      # peso del ControlNet de landmarks
    seed: int = 0

    # Mejoras (las que estudia la ablación)
    use_attributes: bool = True     # prompt con edad y género estimados
    use_controlnet: bool = True     # conserva pose y expresión con landmarks
    use_identity_check: bool = True # varias candidatas + control de identidad
    use_color_fix: bool = True      # ajusta el color al resto de la foto
    n_candidates: int = 4           # candidatas si hay control de identidad
    max_rounds: int = 2             # rondas extra si ninguna candidata es anónima
    id_threshold: float = 0.30      # similitud ArcFace máxima admitida

    # Recorte y máscara (en unidades de la altura de la cara)
    crop_scale: float = 2.2         # el recorte mide 2,2 veces la cara
    forehead: float = 0.45          # cuánto se sube la máscara para cubrir la frente
    mask_dilate: float = 0.06
    feather: float = 0.07

    # Transparencia (AI Act, art. 50)
    label: bool = True


# Configuraciones de la ablación, de la más simple a la completa.
ABLACION = {
    "sd_basico": Config(use_attributes=False, use_controlnet=False,
                        use_identity_check=False, use_color_fix=False),
    "+atributos": Config(use_controlnet=False, use_identity_check=False,
                         use_color_fix=False),
    "+controlnet": Config(use_identity_check=False, use_color_fix=False),
    "+identidad": Config(use_color_fix=False),
    "completo": Config(),
}

BASELINES = ("emborronado", "pixelado", "emoji")


def with_(cfg: Config, **kw) -> Config:
    return replace(cfg, **kw)
