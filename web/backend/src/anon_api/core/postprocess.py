"""Seleccion de candidata, correccion de color en Lab y transparencia"""
import json

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from .faces import similarity


# Identidad
def score_candidates(tools, cands, orig_face, orig_emb, crop):
    """Evalua deteccion, similitud ArcFace, edad, genero y error de 106 landmarks"""
    ref_bbox = crop.to_crop(orig_face.bbox.reshape(2, 2)).ravel()
    ref_lmk = crop.to_crop(orig_face.landmark_2d_106)
    eyes = crop.to_crop(orig_face.kps[:2])
    iod = float(np.linalg.norm(eyes[0] - eyes[1])) + 1e-6
    out = []
    for c in cands:
        f = tools.match(c, ref_bbox)
        if f is None:
            out.append(dict(detected=False, sim=None, age=None, age_err=None, sex_ok=None, nme=None))
            continue
        nme = float(np.linalg.norm(f.landmark_2d_106 - ref_lmk, axis=1).mean() / iod)
        out.append(dict(
            detected=True,
            sim=similarity(orig_emb, f.normed_embedding),
            age=float(f.age),
            age_err=abs(float(f.age) - float(orig_face.age)),
            sex_ok=f.sex == orig_face.sex,
            nme=nme,
        ))
    return out


def choose(scores, threshold, use_age=True, use_sex=True):
    """Elige la candidata valida (< threshold) con menor error de pose y atributos"""
    def attr_error(s):
        e = s["nme"]
        if use_age:
            e += s["age_err"] / 10
        if use_sex and not s["sex_ok"]:
            e += 1
        return e

    ok = [i for i, s in enumerate(scores) if s["detected"] and s["sim"] < threshold]
    if ok:
        return min(ok, key=lambda i: attr_error(scores[i])), True
    detected = [i for i, s in enumerate(scores) if s["detected"]]
    if detected:
        return min(detected, key=lambda i: scores[i]["sim"]), False
    return 0, False


# Color
def color_fix(gen, orig, hard_mask, max_shift=25.0):
    """Compensa en espacio Lab el cambio de tono del VAE usando un anillo exterior"""
    h = hard_mask > 127
    ring = cv2.dilate(hard_mask, np.ones((25, 25), np.uint8)) > 127
    ring &= ~h
    if ring.sum() < 50:
        return gen
    g = cv2.cvtColor(gen, cv2.COLOR_BGR2LAB).astype(np.float32)
    o = cv2.cvtColor(orig, cv2.COLOR_BGR2LAB).astype(np.float32)
    shift = np.clip(o[ring].mean(0) - g[ring].mean(0), -max_shift, max_shift)
    g += shift
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


# Transparencia
AVISO = ("Imagen modificada con IA: algunas caras se han sustituido por caras "
         "sinteticas de personas que no existen")


def add_badge(img, text="Caras sinteticas (IA)"):
    """Etiqueta en la esquina inferior derecha"""
    out = img.copy()
    H, W = out.shape[:2]
    scale = max(0.4, W / 2200)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = int(6 * scale / 0.4)
    x1, y1 = W - pad, H - pad
    x0, y0 = x1 - tw - 2 * pad, y1 - th - 2 * pad
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = (roi * 0.45).astype(np.uint8)
    cv2.putText(out, text, (x0 + pad, y1 - pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_png_with_disclosure(img_bgr, path, report):
    """Guarda el PNG con metadatos IPTC indicando uso de IA"""
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Description", AVISO)
    meta.add_text("DigitalSourceType",
                  "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia")
    meta.add_text("Software", "anonimizador de caras (Metodos Generativos, UPM)")
    meta.add_text("AnonymizationReport", json.dumps(report, ensure_ascii=False))
    Image.fromarray(img_bgr[:, :, ::-1]).save(path, format="PNG", pnginfo=meta)
    return path


def numbered(img, faces, selected=()):
    """Foto con las caras numeradas para que el usuario elija cuales tapar"""
    out = img.copy()
    lw = max(2, img.shape[1] // 400)
    for i, f in enumerate(faces):
        x0, y0, x1, y1 = f.bbox.astype(int)
        col = (60, 60, 230) if i in selected else (80, 200, 80)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, lw)
        fs = max(0.6, (x1 - x0) / 90)
        cv2.putText(out, str(i + 1), (x0 + 2, max(0, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, lw + 1, cv2.LINE_AA)
    return out
