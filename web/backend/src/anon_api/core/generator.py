"""Generador de caras con Stable Diffusion 1.5 Inpainting y ControlNet OpenPose

Acepta checkpoints locales en dos formatos:
- carpeta de diffusers (la que deja ``save_pretrained`` o una descarga de Hugging Face)
- fichero unico ``.safetensors`` / ``.ckpt`` (se carga con ``from_single_file``)
o un identificador de Hugging Face si no hay copia local.
"""
from pathlib import Path

import numpy as np
from PIL import Image


def _to_pil(img_bgr):
    return Image.fromarray(img_bgr[:, :, ::-1].copy())


def _to_bgr(pil):
    return np.asarray(pil.convert("RGB"))[:, :, ::-1].copy()


def pick_device(requested="auto"):
    import torch
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _is_single_file(ref):
    return Path(ref).suffix in (".safetensors", ".ckpt") and Path(ref).is_file()


class DiffusionFaceGenerator:
    def __init__(self, inpaint_model, controlnet_model, device="auto", dtype="auto",
                 local_only=False, cache_dir=None):
        import torch
        from diffusers import (ControlNetModel, StableDiffusionControlNetInpaintPipeline,
                               StableDiffusionInpaintPipeline, UniPCMultistepScheduler)

        self.torch = torch
        self.device = pick_device(device)
        if dtype == "auto":
            # fp16 en GPU y Apple Silicon para que quepa en 8 GB; fp32 en CPU
            torch_dtype = torch.float32 if self.device == "cpu" else torch.float16
        else:
            torch_dtype = getattr(torch, dtype)
        self.dtype = str(torch_dtype).replace("torch.", "")
        kw = dict(torch_dtype=torch_dtype, local_files_only=local_only, cache_dir=cache_dir)
        # Con fp16 se piden los pesos ya en media precision: la descarga ocupa la mitad (~3 GB)
        fp16 = torch_dtype == torch.float16

        def pretrained(cls, ref, **extra):
            if fp16:
                try:
                    return cls.from_pretrained(ref, variant="fp16", **kw, **extra)
                except (OSError, ValueError):
                    pass  # El repositorio o la carpeta no tienen variante fp16
            return cls.from_pretrained(ref, **kw, **extra)

        if _is_single_file(controlnet_model):
            controlnet = ControlNetModel.from_single_file(controlnet_model, **kw)
        else:
            controlnet = pretrained(ControlNetModel, controlnet_model)

        common = dict(controlnet=controlnet, safety_checker=None, requires_safety_checker=False)
        if _is_single_file(inpaint_model):
            pipe = StableDiffusionControlNetInpaintPipeline.from_single_file(inpaint_model, **common, **kw)
        else:
            pipe = pretrained(StableDiffusionControlNetInpaintPipeline, inpaint_model, **common)
        self.model_id = str(inpaint_model)
        self.controlnet_id = str(controlnet_model)

        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.to(self.device)
        if self.device == "mps":
            pipe.enable_attention_slicing()  # Menos memoria unificada a costa de algo de velocidad
        pipe.set_progress_bar_config(disable=True)
        self.pipe_cn = pipe
        # Instancia sin ControlNet compartiendo los mismos pesos
        self.pipe_plain = StableDiffusionInpaintPipeline(
            vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
            unet=pipe.unet, scheduler=pipe.scheduler, safety_checker=None,
            feature_extractor=None, requires_safety_checker=False)
        self.pipe_plain.set_progress_bar_config(disable=True)

    def generate(self, crop_bgr, mask, control, prompt, negative, cfg, n=1, seed=0):
        """Devuelve n candidatas en BGR"""
        # En MPS los generadores se crean en CPU para que la semilla sea reproducible
        gen_device = "cpu" if self.device == "mps" else self.device
        g = [self.torch.Generator(device=gen_device).manual_seed(seed + i) for i in range(n)]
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
    """Generador falso para probar la interfaz sin cargar Stable Diffusion"""
    device = "cpu"
    dtype = "-"
    model_id = "dummy"
    controlnet_id = "dummy"

    def generate(self, crop_bgr, mask, control, prompt, negative, cfg, n=1, seed=0):
        import cv2
        outs = []
        for i in range(n):
            rng = np.random.default_rng(seed + i)
            fill = cv2.GaussianBlur(crop_bgr, (0, 0), 9)
            m = mask[:, :, None] > 127
            out = np.where(m, fill, crop_bgr).astype(np.int16)
            out = np.clip(out + rng.integers(-12, 12, size=3), 0, 255).astype(np.uint8)
            outs.append(out)
        return outs
