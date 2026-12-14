"""Configuracion del servidor leida de variables de entorno o de web/backend/.env"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ANON_", env_file=".env", extra="ignore")

    # Checkpoints: carpeta de diffusers, fichero .safetensors/.ckpt o id de Hugging Face
    inpaint_model: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    controlnet_model: str = "lllyasviel/control_v11p_sd15_openpose"
    # Donde se guardan los pesos descargados de Hugging Face (vacio = ~/.cache/huggingface)
    cache_dir: str | None = None
    # Modelo 1 (Blended Latent): UNet de SD 1.5 base + ControlNet MediaPipe Face.
    # Se carga la primera vez que se pide (CLIP y VAE se comparten con el Modelo 2)
    model1_sd_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    model1_controlnet: str = "CrucibleAI/ControlNetMediaPipeFace"
    model1_controlnet_subfolder: str = "diffusion_sd15"
    model1_preload: bool = False  # True: lo carga al arrancar en vez de en la primera peticion
    # Carpeta que contiene models/buffalo_l de InsightFace
    insightface_root: str = "~/.insightface"
    # No descargar nada de Internet: solo ficheros locales
    local_only: bool = False

    device: str = "auto"       # auto | cuda | mps | cpu
    dtype: str = "auto"        # auto | float16 | float32
    dummy: bool = False        # True: generador falso para probar la interfaz sin SD
    warmup: bool = True        # Genera una vez al arrancar para que la primera peticion no tarde minutos

    steps: int = 30            # Pasos del muestreador (bajar a 20 acelera en Mac)
    max_side: int = 2048       # Lado maximo de la foto subida
    max_sessions: int = 20     # Fotos que se guardan en memoria
    cors_origins: str = "http://localhost:3000"


settings = Settings()
