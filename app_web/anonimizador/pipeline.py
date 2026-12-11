"""Pipeline completo:

foto -> detectar caras -> elegir cuáles -> por cada cara:
  recorte -> máscara + landmarks -> prompt con atributos -> N candidatas
  -> control de identidad -> corrección de color -> pegar en la foto
-> etiqueta de transparencia
"""
import time
from dataclasses import dataclass, field

import numpy as np

from . import baselines
from .config import Config
from .faces import FaceTools
from .geometry import control_image, face_masks, make_crop, paste
from .postprocess import add_badge, choose, color_fix, score_candidates
from .prompts import build_prompt


@dataclass
class FaceJob:
    """Todo lo intermedio de una cara (sirve para las figuras del informe)."""
    crop: object
    patch: np.ndarray
    hard: np.ndarray
    soft: np.ndarray
    control: np.ndarray
    prompt: str
    negative: str
    candidates: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    chosen: int = 0
    anonymous: bool = False
    final: np.ndarray = None
    seconds: float = 0.0
    attrs: dict = field(default_factory=dict)   # correcciones del usuario


class Anonymizer:
    def __init__(self, generator, tools=None):
        self.gen = generator
        self.tools = tools or FaceTools()

    def detect(self, img):
        return self.tools.detect(img)

    # -------------------------------------------------------------- pasos
    def prepare(self, img, face, cfg, attrs=None):
        """attrs (opcional): {"age": int, "sex": "M"/"F", "extra": str} con lo que
        el usuario ha corregido o añadido. Si no hay, se usa la estimación."""
        attrs = {k: v for k, v in (attrs or {}).items() if v not in (None, "")}
        crop, patch = make_crop(img, face, cfg.crop_scale, cfg.size)
        lmk = crop.to_crop(face.landmark_3d_68)
        hard, soft = face_masks(lmk, cfg.size, cfg.forehead, cfg.mask_dilate, cfg.feather)
        prompt, negative = build_prompt(face, cfg.use_attributes, attrs.get("age"),
                                        attrs.get("sex"), attrs.get("extra", ""))
        return FaceJob(crop, patch, hard, soft, control_image(lmk, cfg.size), prompt, negative,
                       attrs=attrs)

    def sample(self, job, cfg, n, seed):
        control = job.control if cfg.use_controlnet else None
        return self.gen.generate(job.patch, job.hard, control, job.prompt, job.negative,
                                 cfg, n=n, seed=seed)

    def select(self, job, face, cfg):
        job.scores = score_candidates(self.tools, job.candidates, face,
                                      face.normed_embedding, job.crop)
        if cfg.use_identity_check:
            # Si el usuario ha corregido la edad o el sexo, el estimador ya se ha
            # equivocado con esta cara: no lo usamos para elegir candidata (si no,
            # premiaría las que se parecen a su estimación errónea).
            a = job.attrs
            age_fixed = "age" in a and int(a["age"]) != int(face.age)
            sex_fixed = "sex" in a and a["sex"] != face.sex
            job.chosen, job.anonymous = choose(job.scores, cfg.id_threshold,
                                               use_age=not age_fixed, use_sex=not sex_fixed)
        else:
            s = job.scores[0]
            job.chosen = 0
            job.anonymous = bool(s["detected"] and s["sim"] < cfg.id_threshold)
        return job

    def finish(self, img, job, cfg):
        best = job.candidates[job.chosen]
        job.final = color_fix(best, job.patch, job.hard) if cfg.use_color_fix else best
        return paste(img, job.final, job.soft, job.crop)

    # -------------------------------------------------------------- una cara
    def anonymize_face(self, img, face, cfg: Config, attrs=None):
        t = time.time()
        job = self.prepare(img, face, cfg, attrs)
        if cfg.use_identity_check:
            for r in range(cfg.max_rounds):
                new = self.sample(job, cfg, cfg.n_candidates, cfg.seed + 1000 * r)
                job.candidates += new
                self.select(job, face, cfg)
                if job.anonymous:
                    break
        else:
            job.candidates = self.sample(job, cfg, 1, cfg.seed)
            self.select(job, face, cfg)
        out = self.finish(img, job, cfg)
        job.seconds = time.time() - t
        return out, job

    # -------------------------------------------------------------- foto entera
    def anonymize(self, img, faces, selected, cfg: Config = Config(), method="generativo",
                  attrs=None):
        """attrs (opcional): {índice de cara: {"age", "sex", "extra"}} con las
        correcciones del usuario."""
        out, report = img.copy(), []
        for i in selected:
            face = faces[i]
            if method in baselines.APPLY:
                out = baselines.APPLY[method](out, face, cfg)
                report.append(dict(cara=i + 1, metodo=method))
                continue
            out, job = self.anonymize_face(out, face, cfg, (attrs or {}).get(i))
            s = job.scores[job.chosen]
            report.append(dict(
                cara=i + 1, metodo="caras sintéticas", anonima=job.anonymous,
                similitud=None if s["sim"] is None else round(s["sim"], 3),
                edad_pedida=int(job.attrs.get("age", int(face.age))),
                sexo_pedido=job.attrs.get("sex", face.sex),
                corregida=_corrected(job.attrs, face),
                edad_original=int(face.age),
                edad_nueva=None if s["age"] is None else int(round(s["age"])),
                error_edad=None if s["age_err"] is None else round(s["age_err"], 1),
                genero_igual=s["sex_ok"], candidatas=len(job.candidates),
                prompt=job.prompt, segundos=round(job.seconds, 1)))
        if cfg.label and method == "generativo" and selected:
            out = add_badge(out)
        return out, report


def _corrected(attrs, face):
    """¿El usuario ha cambiado algo respecto a la estimación?"""
    return (("age" in attrs and int(attrs["age"]) != int(face.age))
            or ("sex" in attrs and attrs["sex"] != face.sex)
            or bool(attrs.get("extra")))
