"""Generador de caras: Stable Diffusion 1.5 en modo inpainting (preentrenado),
con o sin ControlNet de landmarks faciales.

Stable Diffusion es un modelo de difusión latente: un VAE comprime la imagen
(512x512x3 -> 64x64x4), una U-Net quita el ruido en ese espacio latente y un
Transformer (el codificador de texto de CLIP) convierte el prompt en
vectores que la U-Net mira con atención cruzada. En modo inpainting la U-Net
recibe además la máscara y la imagen tapada, así que solo inventa la zona de
la máscara. El ControlNet es una copia entrenable de la mitad de bajada de la
U-Net que recibe la imagen de landmarks y suma sus salidas a la U-Net.
"""
import numpy as np
from PIL import Image

from .config import CONTROLNET_MODEL, INPAINT_MODELS


def _to_pil(img_bgr):
    return Image.fromarray(img_bgr[:, :, ::-1].copy())


def _to_bgr(pil):
    return np.asarray(pil.convert("RGB"))[:, :, ::-1].copy()


class DiffusionFaceGenerator:
    def __init__(self, device=None, dtype=None, inpaint_models=INPAINT_MODELS,
                 controlnet_model=CONTROLNET_MODEL):
        import torch
        from diffusers import (ControlNetModel, StableDiffusionControlNetInpaintPipeline,
                               StableDiffusionInpaintPipeline, UniPCMultistepScheduler)

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)

        controlnet = ControlNetModel.from_pretrained(controlnet_model, torch_dtype=dtype)
        last_error = None
        for repo in inpaint_models:
            try:
                pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
                    repo, controlnet=controlnet, torch_dtype=dtype,
                    safety_checker=None, requires_safety_checker=False)
                self.model_id = repo
                break
            except Exception as e:  # repositorio no disponible: probamos el siguiente
                last_error = e
        else:
            raise RuntimeError(f"No se pudo cargar ningún modelo de inpainting: {last_error}")

        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe_cn = pipe
        # Mismo modelo sin ControlNet (comparte pesos, no ocupa más memoria).
        # No usamos from_pipe(): sin torch_dtype pasa a float32 los módulos
        # compartidos y el ControlNet se queda en float16 (error Float/Half).
        self.pipe_plain = StableDiffusionInpaintPipeline(
            vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
            unet=pipe.unet, scheduler=pipe.scheduler, safety_checker=None,
            feature_extractor=None, requires_safety_checker=False)
        self.pipe_plain.set_progress_bar_config(disable=True)
        dtypes = {n: m.dtype for n, m in pipe.components.items() if hasattr(m, "dtype")}
        assert len(set(dtypes.values())) == 1, f"Componentes con distinto dtype: {dtypes}"

    def generate(self, crop_bgr, mask, control, prompt, negative, cfg, n=1, seed=0):
        """Devuelve n caras candidatas (BGR, size x size)."""
        g = [self.torch.Generator(device=self.device).manual_seed(seed + i) for i in range(n)]
        common = dict(
            prompt=prompt, negative_prompt=negative,
            image=_to_pil(crop_bgr), mask_image=Image.fromarray(mask),
            height=cfg.size, width=cfg.size, strength=1.0,
            num_inference_steps=cfg.steps, guidance_scale=cfg.guidance,
            num_images_per_prompt=n, generator=g,
        )
        if control is not None:
            out = self.pipe_cn(control_image=_to_pil(control),
                               controlnet_conditioning_scale=cfg.control_scale, **common)
        else:
            out = self.pipe_plain(**common)
        return [_to_bgr(im) for im in out.images]


class DummyGenerator:
    """Generador falso para probar el pipeline sin GPU: devuelve el recorte con
    la cara de otra persona (si se le da) o desenfocada, con un tinte de color
    para que la corrección de color tenga algo que corregir."""

    def __init__(self, donors=None):
        self.donors = donors or []

    def generate(self, crop_bgr, mask, control, prompt, negative, cfg, n=1, seed=0):
        outs = []
        for i in range(n):
            rng = np.random.default_rng(seed + i)
            if self.donors:
                donor = self.donors[(seed + i) % len(self.donors)]
                fill = cv2_resize(donor, crop_bgr.shape[1], crop_bgr.shape[0])
            else:
                import cv2
                fill = cv2.GaussianBlur(crop_bgr, (0, 0), 9)
            m = (mask[:, :, None] > 127)
            out = np.where(m, fill, crop_bgr).astype(np.int16)
            out = np.clip(out + rng.integers(-12, 12, size=3), 0, 255).astype(np.uint8)
            outs.append(out)
        return outs


def cv2_resize(img, w, h):
    import cv2
    return cv2.resize(img, (w, h))
