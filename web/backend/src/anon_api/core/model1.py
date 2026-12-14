"""Modelo 1: Blended Latent Diffusion (DDIM, eta=0) con SD 1.5 y ControlNet MediaPipe Face

Port de diffusion_v2/model1_blended_latent.ipynb para inferencia. Se usa la configuracion
ganadora de la ablacion del notebook (ControlNet 0.95, strength 1.0). El CLIP y el VAE se
comparten con el Modelo 2: son los mismos pesos en SD 1.5 y SD 1.5 Inpainting, asi que solo
hace falta cargar la UNet base y el ControlNet de MediaPipe.
"""
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .faces import similarity

CROP_EXPAND = 1.9
GUIDANCE = 7.5
CONTROL_SCALE = 0.95     # Config ganadora en val_eval (anon 1.00, det 1.00, NME 0.045)
STRENGTH = 1.0

NEGATIVE = (
    "cartoon, anime, 3d render, illustration, painting, blurry, deformed face, "
    "asymmetric eyes, extra eyes, uncanny, plastic skin, artifacts"
)

# Contorno ovalado de la cara en la malla de 478 puntos de MediaPipe
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

FEATURES = [
    ("FACE_LANDMARKS_FACE_OVAL", (255, 255, 255)),
    ("FACE_LANDMARKS_LIPS", (10, 180, 250)),
    ("FACE_LANDMARKS_RIGHT_EYE", (10, 200, 180)),
    ("FACE_LANDMARKS_RIGHT_EYEBROW", (180, 220, 10)),
    ("FACE_LANDMARKS_LEFT_EYE", (180, 200, 10)),
    ("FACE_LANDMARKS_LEFT_EYEBROW", (10, 220, 180)),
    ("FACE_LANDMARKS_RIGHT_IRIS", (250, 200, 10)),
    ("FACE_LANDMARKS_LEFT_IRIS", (10, 200, 250)),
]


# Geometria
@dataclass
class Crop1:
    sx1: int
    sy1: int
    side: int


def crop_face(img_rgb, bbox, size=512, expand=CROP_EXPAND):
    """Recorte cuadrado 1.9x alrededor de la caja, subido un 5 % para incluir frente y pelo"""
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2) - 0.05 * bh
    side = int(round(max(bw, bh) * expand))
    sx1, sy1 = int(round(cx - side // 2)), int(round(cy - side // 2))
    pads = (max(0, -sy1), max(0, sy1 + side - h), max(0, -sx1), max(0, sx1 + side - w))
    padded = cv2.copyMakeBorder(img_rgb, *pads, cv2.BORDER_REFLECT_101) if any(pads) else img_rgb
    px, py = sx1 + pads[2], sy1 + pads[0]
    crop = padded[py:py + side, px:px + side]
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp), Crop1(sx1, sy1, side)


def paste_back(full_rgb, gen_rgb, soft, c: Crop1):
    """Alpha blending con la mascara suave en la posicion original"""
    h, w = full_rgb.shape[:2]
    size = gen_rgb.shape[0]
    interp = cv2.INTER_AREA if size > c.side else cv2.INTER_CUBIC
    patch = cv2.resize(gen_rgb, (c.side, c.side), interpolation=interp).astype(np.float32)
    alpha = np.clip(cv2.resize(soft, (c.side, c.side)), 0, 1)[..., None]
    vx1, vy1 = max(0, c.sx1), max(0, c.sy1)
    vx2, vy2 = min(w, c.sx1 + c.side), min(h, c.sy1 + c.side)
    if vx2 <= vx1 or vy2 <= vy1:
        return full_rgb.copy()
    ox, oy = vx1 - c.sx1, vy1 - c.sy1
    a = alpha[oy:oy + vy2 - vy1, ox:ox + vx2 - vx1]
    p = patch[oy:oy + vy2 - vy1, ox:ox + vx2 - vx1]
    out = full_rgb.astype(np.float32)
    out[vy1:vy2, vx1:vx2] = a * p + (1 - a) * out[vy1:vy2, vx1:vx2]
    return np.clip(out, 0, 255).round().astype(np.uint8)


class FaceMesh:
    """MediaPipe FaceLandmarker: mascara ovalada y malla de colores para el ControlNet"""

    def __init__(self, task_path):
        import os
        # MediaPipe importa matplotlib; en Colab el proceso hereda MPLBACKEND=module://matplotlib_inline...,
        # que fuera del kernel no existe y rompe el import
        if os.environ.get("MPLBACKEND", "").startswith("module://"):
            os.environ["MPLBACKEND"] = "Agg"
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_path),
            running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4)
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        self.conns = getattr(mp_vision, "FaceLandmarksConnections", None)

    def control(self, crop_rgb):
        import mediapipe as mp
        h, w = crop_rgb.shape[:2]
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                              data=np.ascontiguousarray(crop_rgb)))
        canvas = np.zeros((h, w, 3), np.uint8)
        if not res.face_landmarks:
            return canvas, None
        pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
        pi = np.round(pts).astype(np.int32)
        th = max(1, round(w / 256))
        drew = False
        for name, color in FEATURES if self.conns else []:
            for c in getattr(self.conns, name, None) or []:
                s, e = (c.start, c.end) if hasattr(c, "start") else c
                if s < len(pi) and e < len(pi):
                    cv2.line(canvas, tuple(pi[s]), tuple(pi[e]), color, th, cv2.LINE_AA)
                    drew = True
        if not drew:
            cv2.polylines(canvas, [pi[FACE_OVAL_IDX]], True, (255, 255, 255), th, cv2.LINE_AA)
        if len(pi) >= 478:
            cv2.circle(canvas, tuple(pi[468]), max(2, th), (10, 200, 250), -1)
            cv2.circle(canvas, tuple(pi[473]), max(2, th), (250, 200, 10), -1)
        return canvas, pts[:468]

    def masks(self, crop_rgb):
        """Mascara suave (dilatada y difuminada) y malla RGB de control"""
        h, w = crop_rgb.shape[:2]
        ctrl, pts = self.control(crop_rgb)
        m = np.zeros((h, w), np.uint8)
        if pts is not None:
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts[FACE_OVAL_IDX]).astype(np.int32)), 255)
        else:
            cv2.ellipse(m, (w // 2, int(h * 0.52)), (int(w * 0.24), int(h * 0.30)), 0, 0, 360, 255, -1)
        k = max(5, round(w * 0.045) | 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        b = max(9, round(w * 0.06) | 1)
        soft = np.clip(cv2.GaussianBlur(m.astype(np.float32) / 255, (b, b), 0), 0, 1)
        return soft, ctrl


def build_prompt(crop_rgb, age, sex, extra=""):
    """Prompt del notebook: franja de edad, genero, luz y tono medidos en el recorte"""
    age = int(round(float(age)))
    if age < 13:
        age_txt = "a child"
    elif age < 22:
        age_txt = "a teenager"
    elif age < 38:
        age_txt = "a young adult"
    elif age < 58:
        age_txt = "a middle-aged"
    else:
        age_txt = "an older"
    if sex == "M":
        subj = f"{age_txt} man" if age >= 18 else f"{age_txt} boy"
    else:
        subj = f"{age_txt} woman" if age >= 18 else f"{age_txt} girl"
    extra = (extra or "").strip().strip(",").strip()
    if extra:
        subj += f", {extra}"
    luma = float(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).mean()) / 255
    light = "dim natural lighting" if luma < 0.35 else ("bright daylight" if luma > 0.68 else "soft natural lighting")
    r, _, b = crop_rgb.mean(axis=(0, 1))
    tone = "warm tone" if r > b + 15 else ("cool tone" if b > r + 15 else "balanced color")
    return (f"realistic candid photograph of {subj}, {light}, {tone}, "
            "natural skin texture, sharp focus, authentic facial features")


# Difusion
class BlendedLatentGenerator:
    """Bucle DDIM propio: en cada paso mezcla el latente generado (cara) con el original
    re-ruidoso al nivel t-1 (fondo), de modo que fuera de la mascara no cambia nada"""

    def __init__(self, base_pipe, sd_model, controlnet_model, controlnet_subfolder,
                 local_only=False, cache_dir=None):
        import torch
        from diffusers import ControlNetModel, DDIMScheduler, UNet2DConditionModel

        self.torch = torch
        self.device = base_pipe.device
        self.dtype = base_pipe.unet.dtype
        # CLIP y VAE compartidos con el Modelo 2
        self.vae, self.text_encoder, self.tokenizer = base_pipe.vae, base_pipe.text_encoder, base_pipe.tokenizer
        kw = dict(torch_dtype=self.dtype, local_files_only=local_only, cache_dir=cache_dir)

        def load(cls, ref, sub):
            if self.dtype == torch.float16:
                try:
                    return cls.from_pretrained(ref, subfolder=sub, variant="fp16", **kw)
                except (OSError, ValueError):
                    pass
            return cls.from_pretrained(ref, subfolder=sub, **kw)

        self.unet = load(UNet2DConditionModel, sd_model, "unet").to(self.device).eval()
        self.controlnet = load(ControlNetModel, controlnet_model, controlnet_subfolder).to(self.device).eval()
        self.scheduler = DDIMScheduler.from_pretrained(sd_model, subfolder="scheduler",
                                                       local_files_only=local_only, cache_dir=cache_dir)
        if str(self.device).startswith("mps"):
            self.unet.set_attention_slice("auto")
            self.controlnet.set_attention_slice("auto")
        self.model_id = str(sd_model)
        self.controlnet_id = str(controlnet_model)

    def _encode(self, prompt, negative):
        toks = self.tokenizer([negative, prompt], padding="max_length",
                              max_length=self.tokenizer.model_max_length,
                              truncation=True, return_tensors="pt")
        return self.text_encoder(toks.input_ids.to(self.device))[0]

    def generate(self, crop_rgb, soft, ctrl_rgb, prompt, steps, seed):
        torch, F = self.torch, self.torch.nn.functional
        dev, dt, sch = self.device, self.dtype, self.scheduler
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.inference_mode():
            img = torch.from_numpy(crop_rgb.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            z0 = self.vae.encode(img.to(dev, self.vae.dtype)).latent_dist.mean * self.vae.config.scaling_factor
            z0 = z0.to(dt)
            m = torch.from_numpy(soft.astype(np.float32))[None, None].to(dev)
            m = F.interpolate(m, size=z0.shape[-2:], mode="bilinear", align_corners=False).clamp(0, 1).to(dt)
            ctrl = torch.from_numpy(ctrl_rgb.astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev, dt)
            ctrl = torch.cat([ctrl, ctrl])
            emb = self._encode(prompt, NEGATIVE)

            sch.set_timesteps(steps, device=dev)
            init = max(1, min(round(steps * STRENGTH), steps))
            ts = sch.timesteps[steps - init:]
            eps_init = torch.randn(z0.shape, generator=g, dtype=torch.float32).to(dev, dt)
            eps_bg = torch.randn(z0.shape, generator=g, dtype=torch.float32).to(dev, dt)
            z = sch.add_noise(z0, eps_init, ts[:1]) if init < steps else eps_init * sch.init_noise_sigma

            for i, t in enumerate(ts):
                x = sch.scale_model_input(torch.cat([z, z]), t)
                down, mid = self.controlnet(x, t, encoder_hidden_states=emb, controlnet_cond=ctrl,
                                            conditioning_scale=CONTROL_SCALE, return_dict=False)
                e = self.unet(x, t, encoder_hidden_states=emb, down_block_additional_residuals=down,
                              mid_block_additional_residual=mid).sample
                eu, ec = e.chunk(2)
                z_fg = sch.step(eu + GUIDANCE * (ec - eu), t, z, eta=0.0).prev_sample
                # Fondo: latente original re-ruidoso al nivel del siguiente paso
                z_bg = sch.add_noise(z0, eps_bg, ts[i + 1:i + 2]) if i < len(ts) - 1 else z0
                z = m * z_fg + (1 - m) * z_bg

            dec = self.vae.decode((z / self.vae.config.scaling_factor).to(self.vae.dtype)).sample
            gen = ((dec[0].float().permute(1, 2, 0) + 1) * 127.5).clamp(0, 255).cpu().numpy()
        a = np.clip(soft, 0, 1)[..., None]
        return np.clip(a * gen + (1 - a) * crop_rgb.astype(np.float32), 0, 255).round().astype(np.uint8)


class DummyBlended:
    """Sustituto sin difusion para probar la interfaz"""
    device = "cpu"
    model_id = "dummy"
    controlnet_id = "dummy"

    def generate(self, crop_rgb, soft, ctrl_rgb, prompt, steps, seed):
        fill = cv2.GaussianBlur(crop_rgb, (0, 0), 6)
        fill = np.clip(fill.astype(np.int16) + np.int16(seed % 7 * 4 - 12), 0, 255)
        a = soft[..., None]
        return (a * fill + (1 - a) * crop_rgb).astype(np.uint8)


# Pipeline
class Model1:
    def __init__(self, generator, mesh: FaceMesh, tools):
        self.gen, self.mesh, self.tools = generator, mesh, tools

    def anonymize_face(self, img_bgr, face, cfg, attrs=None):
        attrs = {k: v for k, v in (attrs or {}).items() if v not in (None, "")}
        t = time.time()
        rgb = img_bgr[:, :, ::-1]
        crop, c = crop_face(rgb, face.bbox, cfg.size)
        soft, ctrl = self.mesh.masks(crop)
        prompt = build_prompt(crop, attrs.get("age", face.age), attrs.get("sex", face.sex),
                              attrs.get("extra", ""))
        gen = self.gen.generate(crop, soft, ctrl, prompt, cfg.steps, cfg.seed)
        out = paste_back(rgb, gen, soft, c)[:, :, ::-1].copy()
        return out, prompt, time.time() - t

    def anonymize(self, img, faces, selected, cfg, attrs=None):
        out, report = img.copy(), []
        for i in selected:
            face = faces[i]
            a = (attrs or {}).get(i) or {}
            out, prompt, secs = self.anonymize_face(out, face, cfg, a)
            ev = evaluate(self.tools, out, face)
            report.append(dict(
                cara=i + 1, metodo="blended latent", anonima=ev["anonima"],
                similitud=ev["similitud"],
                edad_pedida=int(a.get("age", int(face.age))), sexo_pedido=a.get("sex", face.sex),
                corregida=bool(a), edad_original=int(face.age), edad_nueva=ev["edad"],
                genero_igual=ev["genero_igual"], candidatas=1, prompt=prompt,
                segundos=round(secs, 1)))
        return out, report


def evaluate(tools, img_bgr, face, threshold=0.30):
    """ArcFace sobre la foto final: cara en la misma posicion comparada con la original"""
    f = tools.match(img_bgr, face.bbox)
    if f is None:
        emb = tools.embedding_at(img_bgr, face)
        sim = similarity(face.normed_embedding, emb)
        return dict(similitud=round(sim, 3), anonima=False, edad=None, genero_igual=None, detectada=False)
    sim = similarity(face.normed_embedding, f.normed_embedding)
    return dict(similitud=round(sim, 3), anonima=sim < threshold, edad=int(round(float(f.age))),
                genero_igual=f.sex == face.sex, detectada=True)
