"""Evaluación: compara las técnicas de siempre (emborronar, pixelar, emoji)
con el método generativo y con cada paso de la ablación.

Por imagen de test se genera una sola vez el lote de candidatas con ControlNet
y atributos, y de ahí salen tres filas: "+controlnet" (la candidata 0),
"+identidad" (la elegida por el control de identidad) y "completo" (la
elegida, con corrección de color). Así la comparación es justa y cuesta menos.
"""
import glob
import json
import os
import time
from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np

from . import baselines
from .config import ABLACION, BASELINES, Config
from .metrics import InceptionScores, calibrate_threshold, evaluate_face, face_crop
from .pipeline import Anonymizer

METODOS = ["original", *BASELINES, *ABLACION]


def list_images(root):
    exts = (".jpg", ".jpeg", ".png")
    hq = [d for d in glob.glob(os.path.join(root, "**", "CelebA-HQ-img"), recursive=True)]
    base = hq[0] if hq else root
    files = [p for p in glob.glob(os.path.join(base, "**", "*"), recursive=True)
             if p.lower().endswith(exts) and "mask" not in p.lower()]
    return sorted(files)


def load(path, max_side=512):
    img = cv2.imread(path)
    if img is None:
        return None
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def collect(tools, paths, n, min_face=64, max_side=512):
    """Imágenes con al menos una cara grande; nos quedamos con la mayor."""
    out = []
    for p in paths:
        img = load(p, max_side)
        if img is None:
            continue
        faces = [f for f in tools.detect(img) if f.bbox[2] - f.bbox[0] >= min_face]
        if faces:
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            out.append((p, img, face))
        if len(out) >= n:
            break
    return out


def run_evaluation(images_root, out_dir, generator, tools, n=200, n_ref=500, steps=30,
                   seed=0, save_examples=8, far=1e-3, log=print):
    os.makedirs(out_dir, exist_ok=True)
    paths = list_images(images_root)
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)
    log(f"{len(paths)} imágenes encontradas")

    test = collect(tools, paths, n)
    used = {p for p, _, _ in test}
    ref = collect(tools, [p for p in paths if p not in used], n_ref)
    log(f"test: {len(test)} · referencia: {len(ref)}")

    # Caras reales de referencia: umbral de identidad y estadísticas para FID/KID
    real_embs = [f.normed_embedding for _, _, f in ref]
    thr = calibrate_threshold(real_embs, far) if len(ref) >= 30 else 0.30
    log(f"umbral 'misma persona' (FAR={far}): {thr:.3f}")
    scorer = InceptionScores(n_fake=len(test), n_real=len(ref))
    scorer.add_real([face_crop(img, f) for _, img, f in ref])

    an = Anonymizer(generator, tools)
    rows, crops, examples, steps_job = [], defaultdict(list), [], None
    t_start = time.time()
    for k, (path, img, face) in enumerate(test):
        outs, secs = {"original": img}, {"original": 0.0}
        base_cfg = Config(steps=steps, seed=seed + k)
        for b in BASELINES:
            t = time.time()
            outs[b] = baselines.APPLY[b](img, face, base_cfg)
            secs[b] = time.time() - t

        for name in ("sd_basico", "+atributos"):
            cfg = replace(ABLACION[name], steps=steps, seed=seed + k)
            outs[name], job = an.anonymize_face(img, face, cfg)
            secs[name] = job.seconds

        # Lote compartido: ControlNet + atributos, varias candidatas
        cfg = replace(ABLACION["completo"], steps=steps, seed=seed + k)
        t = time.time()
        job = an.prepare(img, face, cfg)
        job.candidates = an.sample(job, cfg, cfg.n_candidates, cfg.seed)
        t_batch = time.time() - t

        j0 = replace(job, candidates=job.candidates[:1])
        cfg_cn = replace(ABLACION["+controlnet"], steps=steps, seed=seed + k)
        an.select(j0, face, cfg_cn)
        outs["+controlnet"] = an.finish(img, j0, cfg_cn)
        secs["+controlnet"] = t_batch / cfg.n_candidates

        an.select(job, face, cfg)
        for r in range(1, cfg.max_rounds):
            if job.anonymous:
                break
            job.candidates += an.sample(job, cfg, cfg.n_candidates, cfg.seed + 1000 * r)
            an.select(job, face, cfg)
        t_total = time.time() - t
        cfg_id = replace(ABLACION["+identidad"], steps=steps, seed=seed + k)
        outs["+identidad"] = an.finish(img, job, cfg_id)
        outs["completo"] = an.finish(img, job, cfg)
        secs["+identidad"] = secs["completo"] = t_total
        if steps_job is None:
            steps_job = (img, face, job)

        for name in METODOS:
            row = evaluate_face(tools, outs[name], face)
            row.update(method=name, image=os.path.basename(path), seconds=secs[name])
            rows.append(row)
            crops[name].append(face_crop(outs[name], face))
        if k < save_examples:
            examples.append({m: face_crop(outs[m], face) for m in METODOS})
        if (k + 1) % 10 == 0 or k + 1 == len(test):
            el = time.time() - t_start
            log(f"{k + 1}/{len(test)} imágenes · {el / 60:.1f} min · ~{el / (k + 1) * (len(test) - k - 1) / 60:.0f} min restantes")

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "resultados_por_imagen.csv"), index=False)
    summary = summarize(df, crops, scorer, thr)
    summary.to_csv(os.path.join(out_dir, "resumen.csv"))
    with open(os.path.join(out_dir, "resumen.md"), "w") as f:
        f.write(summary.to_markdown(floatfmt=".3f"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dict(n=len(test), n_ref=len(ref), steps=steps, seed=seed, threshold=thr,
                       model=getattr(generator, "model_id", type(generator).__name__)), f, indent=2)

    from .figures import ablation_bars, examples_grid, privacy_vs_realism, steps_figure
    examples_grid(examples, METODOS, os.path.join(out_dir, "ejemplos.png"))
    ablation_bars(summary, os.path.join(out_dir, "metricas.png"))
    privacy_vs_realism(summary, os.path.join(out_dir, "privacidad_vs_naturalidad.png"))
    if steps_job is not None:
        steps_figure(*steps_job, os.path.join(out_dir, "pasos_metodo.png"), thr)
    log(f"Hecho en {(time.time() - t_start) / 60:.1f} min. Resultados en {out_dir}")
    return summary


def summarize(df, crops, scorer, thr):
    import pandas as pd
    g = df.groupby("method", sort=False)
    s = pd.DataFrame({
        "similitud_id": g["sim"].mean(),
        "reidentificadas_%": g["sim"].apply(lambda x: 100 * (x > thr).mean()),
        "detectadas_%": g["detected"].mean() * 100,
        "error_edad": g["age_err"].mean(),
        "genero_ok_%": g["sex_ok"].mean() * 100,
        "nme_landmarks": g["nme"].mean(),
        "segundos": g["seconds"].mean(),
    })
    fid, kid, kid_std = {}, {}, {}
    for m in s.index:
        fid[m], kid[m], kid_std[m] = scorer.score(crops[m])
    s["FID"], s["KID"], s["KID_std"] = pd.Series(fid), pd.Series(kid), pd.Series(kid_std)
    return s.reindex([m for m in METODOS if m in s.index])
