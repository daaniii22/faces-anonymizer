"""Método de Dani, para compararlo con el nuestro en la misma app.

Código original: daaniii22/faces-anonymizer, model_blended_latent/model_blended_latent.ipynb.
Mismo algoritmo y mismos parámetros que su notebook:

  recorte 1,9x -> malla de 478 puntos con MediaPipe FaceLandmarker ->
  máscara (óvalo de la cara) + imagen de control para ControlNet MediaPipe Face ->
  Stable Diffusion 1.5 con su propio bucle DDIM y Blended Latent Diffusion
  (en cada paso, fuera de la máscara se vuelve a poner el fondo original con ruido) ->
  una sola cara por persona (sin control de identidad) -> pegar con máscara suave.

Lo único que cambia respecto a su notebook:
  - está empaquetado en una clase (sin variables globales) y recibe la foto en BGR;
  - la edad y el sexo del prompt pueden venir de la tabla de la app (corregidos),
    para que los dos métodos reciban exactamente la misma información;
  - por defecto usa su configuración base (ControlNet 0,65, strength 1,0, 30 pasos).
"""
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNET_MODEL_ID = "CrucibleAI/ControlNetMediaPipeFace"
CONTROLNET_SUBFOLDER = "diffusion_sd15"
IMG_SIZE = 512
LATENT_SIZE = 64
CROP_EXPAND = 1.9
NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE = 7.5
SEED = 1234
CONFIG_BASE = {"use_controlnet": True, "control_scale": 0.65, "strength": 1.0, "num_steps": 30}

# 36 de los 478 puntos de MediaPipe: contorno ovalado de la cara, en sentido horario desde la frente
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]


class DaniBlendedLatent:
    def __init__(self, device=None, cache_dir="/kaggle/working"):
        import torch
        from diffusers import AutoencoderKL, ControlNetModel, DDIMScheduler, UNet2DConditionModel
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        from transformers import CLIPTextModel, CLIPTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        # --- MediaPipe FaceLandmarker (malla de 478 puntos)
        try:
            from huggingface_hub import hf_hub_download
            task = hf_hub_download(repo_id="litert-community/MediaPipe-FaceLandmarker",
                                   filename="face_landmarker.task")
        except Exception:
            task = str(Path(cache_dir) / "face_landmarker.task")
            if not Path(task).exists():
                urllib.request.urlretrieve(
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                    "face_landmarker/float16/1/face_landmarker.task", task)
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task),
            running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4)
        self.mp_vision = mp_vision
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

        # --- Stable Diffusion 1.5 + ControlNet MediaPipe Face (todo congelado)
        def fp16(cls, sub):
            kw = dict(subfolder=sub, torch_dtype=self.dtype)
            if self.dtype == torch.float16:
                try:   # mismos pesos en fp16: descarga la mitad
                    return cls.from_pretrained(SD_MODEL_ID, variant="fp16", **kw)
                except Exception:
                    pass
            return cls.from_pretrained(SD_MODEL_ID, **kw)

        self.tokenizer = CLIPTokenizer.from_pretrained(SD_MODEL_ID, subfolder="tokenizer")
        self.text_encoder = fp16(CLIPTextModel, "text_encoder").to(self.device).eval()
        # VAE en fp32 para evitar saturaciones o NaN al decodificar (como en su notebook)
        self.vae = AutoencoderKL.from_pretrained(SD_MODEL_ID, subfolder="vae",
                                                 torch_dtype=torch.float32).to(self.device).eval()
        self.unet = fp16(UNet2DConditionModel, "unet").to(self.device).eval()
        self.scheduler = DDIMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")
        self.controlnet = ControlNetModel.from_pretrained(
            CONTROLNET_MODEL_ID, subfolder=CONTROLNET_SUBFOLDER, torch_dtype=self.dtype,
            use_safetensors=False).to(self.device).eval()
        for m in (self.text_encoder, self.vae, self.unet, self.controlnet):
            m.requires_grad_(False)

    # ------------------------------------------------------------------ recorte
    @staticmethod
    def crop_face_with_context(img_rgb, bbox, expand=CROP_EXPAND, out_size=IMG_SIZE):
        """Recorta un parche cuadrado expandido (512x512) y guarda las coordenadas"""
        h, w = img_rgb.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        cy_shift = cy - 0.05 * bh  # Sube el centro para incluir frente y parte del pelo
        side = int(round(max(bw, bh) * expand))
        half = side // 2
        sx1, sy1 = int(round(cx - half)), int(round(cy_shift - half))
        sx2, sy2 = sx1 + side, sy1 + side

        pad_left, pad_top = max(0, -sx1), max(0, -sy1)
        pad_right, pad_bottom = max(0, sx2 - w), max(0, sy2 - h)
        if any(p > 0 for p in (pad_left, pad_top, pad_right, pad_bottom)):
            padded = cv2.copyMakeBorder(img_rgb, pad_top, pad_bottom, pad_left, pad_right,
                                        cv2.BORDER_REFLECT_101)
        else:
            padded = img_rgb

        px1, py1 = sx1 + pad_left, sy1 + pad_top
        crop = padded[py1:py1 + side, px1:px1 + side]
        interp = cv2.INTER_AREA if side > out_size else cv2.INTER_CUBIC
        crop_resized = cv2.resize(crop, (out_size, out_size), interpolation=interp)
        meta = {"sx1": sx1, "sy1": sy1, "sx2": sx2, "sy2": sy2, "side": side,
                "img_h": h, "img_w": w, "face_width_px": bw}
        return crop_resized, meta

    @staticmethod
    def paste_face_back(full_rgb, crop_gen_rgb, mask_soft, crop_meta):
        """Pega el rostro anonimizado sobre la imagen original con alpha blending con mask_soft"""
        h, w = full_rgb.shape[:2]
        side = crop_meta["side"]
        sx1, sy1, sx2, sy2 = crop_meta["sx1"], crop_meta["sy1"], crop_meta["sx2"], crop_meta["sy2"]

        interp = cv2.INTER_AREA if IMG_SIZE > side else cv2.INTER_CUBIC
        patch_rgb = cv2.resize(crop_gen_rgb, (side, side), interpolation=interp).astype(np.float32) / 255.0
        patch_alpha = np.clip(cv2.resize(mask_soft, (side, side), interpolation=cv2.INTER_LINEAR)
                              .astype(np.float32), 0.0, 1.0)[..., None]

        vx1, vy1 = max(0, sx1), max(0, sy1)
        vx2, vy2 = min(w, sx2), min(h, sy2)
        if vx2 <= vx1 or vy2 <= vy1:
            return full_rgb.copy()
        ox1, oy1 = vx1 - sx1, vy1 - sy1
        ox2, oy2 = ox1 + (vx2 - vx1), oy1 + (vy2 - vy1)

        out = full_rgb.astype(np.float32) / 255.0
        alpha_slice = patch_alpha[oy1:oy2, ox1:ox2]
        out[vy1:vy2, vx1:vx2] = (alpha_slice * patch_rgb[oy1:oy2, ox1:ox2]
                                 + (1.0 - alpha_slice) * out[vy1:vy2, vx1:vx2])
        return np.clip(out * 255.0, 0.0, 255.0).round().astype(np.uint8)

    # ------------------------------------------------------------------ máscara y control
    def _draw_mediapipe_control_image(self, crop_rgb):
        """Dibuja el mapa RGB de malla facial que espera ControlNetMediaPipeFace"""
        import mediapipe as mp
        h, w = crop_rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rgb))
        res = self.face_landmarker.detect(mp_img)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        if not res.face_landmarks:
            return canvas, None

        pts_xy = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)
        pts_int = np.round(pts_xy).astype(np.int32)
        f_thick = max(1, int(round(w / 256)))

        conns_cls = getattr(self.mp_vision, "FaceLandmarksConnections", None)
        feature_specs = [
            ("FACE_LANDMARKS_FACE_OVAL", (255, 255, 255)),
            ("FACE_LANDMARKS_LIPS", (10, 180, 250)),
            ("FACE_LANDMARKS_RIGHT_EYE", (10, 200, 180)),
            ("FACE_LANDMARKS_RIGHT_EYEBROW", (180, 220, 10)),
            ("FACE_LANDMARKS_LEFT_EYE", (180, 200, 10)),
            ("FACE_LANDMARKS_LEFT_EYEBROW", (10, 220, 180)),
            ("FACE_LANDMARKS_RIGHT_IRIS", (250, 200, 10)),
            ("FACE_LANDMARKS_LEFT_IRIS", (10, 200, 250)),
        ]
        drew_any = False
        if conns_cls is not None:
            for attr_name, color_rgb in feature_specs:
                conn_list = getattr(conns_cls, attr_name, None)
                if not conn_list:
                    continue
                for conn in conn_list:
                    s_idx = conn.start if hasattr(conn, "start") else conn[0]
                    e_idx = conn.end if hasattr(conn, "end") else conn[1]
                    if s_idx < len(pts_int) and e_idx < len(pts_int):
                        cv2.line(canvas, tuple(int(v) for v in pts_int[s_idx]),
                                 tuple(int(v) for v in pts_int[e_idx]), color_rgb, f_thick, cv2.LINE_AA)
                        drew_any = True
        if not drew_any:
            cv2.polylines(canvas, [pts_int[FACE_OVAL_IDX]], isClosed=True, color=(255, 255, 255),
                          thickness=f_thick, lineType=cv2.LINE_AA)
        if len(pts_int) >= 478:
            cv2.circle(canvas, tuple(int(v) for v in pts_int[468]), max(2, f_thick), (10, 200, 250), -1)
            cv2.circle(canvas, tuple(int(v) for v in pts_int[473]), max(2, f_thick), (250, 200, 10), -1)
        return canvas, pts_xy[:468]

    def extract_face_masks_and_control(self, crop_rgb):
        """Construye mask_bin, mask_soft (blending) y malla RGB para ControlNet"""
        h, w = crop_rgb.shape[:2]
        ctrl_rgb, pts_xy = self._draw_mediapipe_control_image(crop_rgb)
        mask_bin = np.zeros((h, w), dtype=np.uint8)
        if pts_xy is not None:
            hull = cv2.convexHull(np.round(pts_xy[FACE_OVAL_IDX]).astype(np.int32))
            cv2.fillConvexPoly(mask_bin, hull, 255)
        else:
            cv2.ellipse(mask_bin, (w // 2, int(h * 0.52)), (int(w * 0.24), int(h * 0.30)), 0, 0, 360, 255, -1)
        dil_k = max(5, int(round(w * 0.045)) | 1)
        mask_dil = cv2.dilate(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)),
                              iterations=1)
        blur_k = max(9, int(round(w * 0.06)) | 1)
        mask_soft = np.clip(cv2.GaussianBlur(mask_dil.astype(np.float32) / 255.0, (blur_k, blur_k), 0), 0.0, 1.0)
        mask_bin_f = (mask_dil > 127).astype(np.float32)
        return mask_bin_f, mask_soft, ctrl_rgb, pts_xy is not None

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def build_attribute_prompt(face_obj, crop_rgb):
        """Genera un prompt con edad aproximada, genero aparente e iluminacion"""
        age = int(getattr(face_obj, "age", 30)) if face_obj is not None and getattr(face_obj, "age", None) is not None else 30
        gender = getattr(face_obj, "gender", None) if face_obj is not None else None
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
        if gender == 1:
            subj = f"{age_txt} man" if age >= 18 else f"{age_txt} boy"
        elif gender == 0:
            subj = f"{age_txt} woman" if age >= 18 else f"{age_txt} girl"
        else:
            subj = f"{age_txt} person"

        mean_luma = float(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).mean()) / 255.0
        light_txt = "dim natural lighting" if mean_luma < 0.35 else (
            "bright daylight" if mean_luma > 0.68 else "soft natural lighting")
        r_mean, _, b_mean = crop_rgb.mean(axis=(0, 1))
        tone_txt = "warm tone" if r_mean > b_mean + 15 else ("cool tone" if b_mean > r_mean + 15 else "balanced color")
        pos_prompt = (f"realistic candid photograph of {subj}, {light_txt}, {tone_txt}, "
                      "natural skin texture, sharp focus, authentic facial features")
        neg_prompt = ("cartoon, anime, 3d render, illustration, painting, blurry, deformed face, "
                      "asymmetric eyes, extra eyes, uncanny, plastic skin, artifacts")
        return pos_prompt, neg_prompt

    # ------------------------------------------------------------------ difusión
    def _encode_prompt(self, pos_prompt, neg_prompt):
        """Codifica prompt negativo y positivo con CLIP en un tensor (2, 77, 768) para CFG"""
        toks = self.tokenizer([neg_prompt, pos_prompt], padding="max_length",
                              max_length=self.tokenizer.model_max_length, truncation=True, return_tensors="pt")
        with self.torch.inference_mode():
            return self.text_encoder(toks.input_ids.to(self.device))[0]

    def blended_ddim_anonymize(self, crop_rgb, mask_soft, ctrl_rgb, pos_prompt, neg_prompt,
                               use_controlnet=True, control_scale=0.65, strength=1.0,
                               num_inference_steps=NUM_INFERENCE_STEPS, guidance_scale=GUIDANCE_SCALE,
                               seed=SEED):
        """Ejecuta el bucle DDIM determinista (eta=0) con Blended Latent Diffusion y ControlNet"""
        torch, F = self.torch, self.torch.nn.functional
        dev, dt = self.device, self.dtype
        vae, unet, controlnet, scheduler = self.vae, self.unet, self.controlnet, self.scheduler
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        img_t = torch.from_numpy(crop_rgb.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        mask_t = torch.from_numpy(mask_soft.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(dev)
        ctrl_t = torch.from_numpy(ctrl_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=dt)
        ctrl_cfg = torch.cat([ctrl_t, ctrl_t], dim=0)

        with torch.inference_mode():
            z_orig = (vae.encode(img_t).latent_dist.mean * vae.config.scaling_factor).to(dtype=dt)
            m_lat = torch.clamp(F.interpolate(mask_t, size=(LATENT_SIZE, LATENT_SIZE), mode="bilinear",
                                              align_corners=False), 0.0, 1.0).to(dtype=dt)
            text_embs_cfg = self._encode_prompt(pos_prompt, neg_prompt)

            scheduler.set_timesteps(num_inference_steps, device=dev)
            all_timesteps = scheduler.timesteps
            init_steps = max(1, min(int(round(num_inference_steps * strength)), num_inference_steps))
            t_start = num_inference_steps - init_steps
            timesteps = all_timesteps[t_start:]

            # Ruido inicial y ruido fijo de fondo
            eps_init = torch.randn(z_orig.shape, generator=gen, device=dev, dtype=dt)
            eps_bg = torch.randn(z_orig.shape, generator=gen, device=dev, dtype=dt)
            z_t = scheduler.add_noise(z_orig, eps_init, timesteps[0:1]) if t_start > 0 else (eps_init * scheduler.init_noise_sigma)

            for idx, t in enumerate(timesteps):
                latent_in = scheduler.scale_model_input(torch.cat([z_t, z_t], dim=0), t)
                if use_controlnet and control_scale > 0.0:
                    down_res, mid_res = controlnet(latent_in, t, encoder_hidden_states=text_embs_cfg,
                                                   controlnet_cond=ctrl_cfg, conditioning_scale=float(control_scale),
                                                   return_dict=False)
                else:
                    down_res, mid_res = None, None
                noise_pred = unet(latent_in, t, encoder_hidden_states=text_embs_cfg,
                                  down_block_additional_residuals=down_res,
                                  mid_block_additional_residual=mid_res).sample
                eps_uncond, eps_cond = noise_pred.chunk(2)
                eps_hat = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

                # Paso DDIM determinista
                z_prev_fg = scheduler.step(eps_hat, t, z_t, eta=0.0, return_dict=True).prev_sample
                # Mezcla latente con el fondo a nivel t_prev
                z_prev_bg = (scheduler.add_noise(z_orig, eps_bg, timesteps[idx + 1].unsqueeze(0))
                             if idx < len(timesteps) - 1 else z_orig)
                z_t = m_lat * z_prev_fg + (1.0 - m_lat) * z_prev_bg

            dec = vae.decode(z_t.float() / vae.config.scaling_factor).sample
            gen_01 = torch.clamp((dec[0].permute(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0).cpu().numpy()

        orig_01 = crop_rgb.astype(np.float32) / 255.0
        alpha = np.clip(mask_soft, 0.0, 1.0)[..., None]
        return np.clip((alpha * gen_01 + (1.0 - alpha) * orig_01) * 255.0, 0.0, 255.0).round().astype(np.uint8)

    # ------------------------------------------------------------------ una cara / foto entera
    def anonymize_face(self, img_rgb, face, attrs=None, seed=SEED, cfg=CONFIG_BASE):
        """Anonimiza una cara de la foto (RGB). attrs: {"age", "sex", "extra"} de la app."""
        a = attrs or {}
        crop, meta = self.crop_face_with_context(img_rgb, face.bbox)
        _, mask_soft, ctrl, malla_ok = self.extract_face_masks_and_control(crop)
        sex = a.get("sex", face.sex)
        fobj = SimpleNamespace(age=a.get("age", int(face.age)), gender=1 if sex == "M" else 0)
        pos, neg = self.build_attribute_prompt(fobj, crop)
        if a.get("extra"):
            pos = f"{pos}, {a['extra']}"
        gen = self.blended_ddim_anonymize(crop, mask_soft, ctrl, pos, neg,
                                          use_controlnet=bool(cfg["use_controlnet"]),
                                          control_scale=float(cfg["control_scale"]),
                                          strength=float(cfg["strength"]),
                                          num_inference_steps=int(cfg["num_steps"]), seed=seed)
        return self.paste_face_back(img_rgb, gen, mask_soft, meta), dict(prompt=pos, malla=malla_ok)

    def anonymize(self, img_bgr, faces, selected, attrs=None, seed=0, label=True, tools=None):
        """Misma interfaz y mismo informe que Anonymizer.anonymize, para la app."""
        from .metrics import evaluate_face
        from .postprocess import add_badge
        out = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        report = []
        for offset, i in enumerate(selected):
            face, a = faces[i], (attrs or {}).get(i) or {}
            t = time.time()
            out, info = self.anonymize_face(out, face, a, seed=SEED + int(seed) + offset)
            row = dict(cara=i + 1, metodo="Dani (Blended Latent)", prompt=info["prompt"],
                       malla_mediapipe=info["malla"], edad_pedida=int(a.get("age", int(face.age))),
                       sexo_pedido=a.get("sex", face.sex),
                       corregida=("age" in a and int(a["age"]) != int(face.age)) or
                                 ("sex" in a and a["sex"] != face.sex) or bool(a.get("extra")),
                       segundos=round(time.time() - t, 1))
            report.append(row)
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        if tools is not None:   # métricas medidas igual que en el nuestro: en la foto final
            for row in report:
                m = evaluate_face(tools, out, faces[row["cara"] - 1])
                row.update(similitud=round(float(m["sim"]), 3), detectada=bool(m["detected"]),
                           anonima=bool(m["detected"] and m["sim"] < 0.30))
        if label and selected:
            out = add_badge(out)
        return out, report
