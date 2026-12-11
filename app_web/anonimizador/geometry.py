"""Recortes alrededor de cada cara, máscara de la cara e imagen de control.

Todo se calcula a partir de los 68 landmarks de InsightFace, que siguen el
orden estándar iBUG/300W (0-16 mandíbula, 17-26 cejas, 27-35 nariz,
36-47 ojos, 48-67 boca). OpenPose usa ese mismo orden para la cara.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Crop:
    x0: int       # esquina del recorte en la imagen original (puede ser < 0)
    y0: int
    side: int     # lado del recorte en píxeles de la imagen original
    size: int     # lado del recorte reescalado que ve el modelo

    @property
    def scale(self):
        return self.size / self.side

    def to_crop(self, pts):
        return (np.asarray(pts, np.float32)[:, :2] - [self.x0, self.y0]) * self.scale


def face_height(lmk68):
    brows = lmk68[17:27, :2].mean(0)
    return float(np.linalg.norm(lmk68[8, :2] - brows))


def make_crop(img, face, crop_scale, size):
    """Recorte cuadrado centrado en la cara, algo desplazado hacia arriba para
    incluir frente y pelo. Si se sale de la foto, se rellena con los bordes."""
    lmk = face.landmark_3d_68[:, :2]
    h = face_height(face.landmark_3d_68)
    cx, cy = lmk[:, 0].mean(), lmk[:, 1].mean() - 0.25 * h
    side = int(round(crop_scale * 1.6 * h))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    crop = Crop(x0, y0, side, size)
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    src = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101) if pad else img
    patch = src[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    return crop, cv2.resize(patch, (size, size), interpolation=cv2.INTER_CUBIC if side < size else cv2.INTER_AREA)


def paste(img, patch, alpha, crop):
    """Pega `patch` (size x size) en la imagen con la transparencia `alpha`."""
    out = img.copy()
    patch = cv2.resize(patch, (crop.side, crop.side), interpolation=cv2.INTER_AREA if crop.side < crop.size else cv2.INTER_CUBIC)
    alpha = cv2.resize(alpha, (crop.side, crop.side), interpolation=cv2.INTER_LINEAR)
    H, W = img.shape[:2]
    ix0, iy0 = max(crop.x0, 0), max(crop.y0, 0)
    ix1, iy1 = min(crop.x0 + crop.side, W), min(crop.y0 + crop.side, H)
    if ix1 <= ix0 or iy1 <= iy0:
        return out
    px0, py0 = ix0 - crop.x0, iy0 - crop.y0
    p = patch[py0:py0 + iy1 - iy0, px0:px0 + ix1 - ix0].astype(np.float32)
    a = alpha[py0:py0 + iy1 - iy0, px0:px0 + ix1 - ix0, None].astype(np.float32)
    region = out[iy0:iy1, ix0:ix1].astype(np.float32)
    out[iy0:iy1, ix0:ix1] = np.clip(region * (1 - a) + p * a, 0, 255).astype(np.uint8)
    return out


def face_masks(lmk68_crop, size, forehead, dilate, feather):
    """Devuelve (máscara dura para el inpainting, alfa suave para pegar).

    La máscara es la envolvente convexa de mandíbula y cejas, más las cejas
    desplazadas hacia arriba para tapar también la frente."""
    lmk = lmk68_crop[:, :2]
    h = float(np.linalg.norm(lmk[8] - lmk[17:27].mean(0)))
    up = lmk[17:27].mean(0) - lmk[8]
    up /= np.linalg.norm(up) + 1e-8
    pts = np.concatenate([lmk[0:27], lmk[17:27] + up * forehead * h])
    hard = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(hard, cv2.convexHull(pts.astype(np.int32)), 255)
    k = max(3, int(dilate * h) | 1)
    hard = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    s = max(1.0, feather * h)
    soft = cv2.GaussianBlur(hard.astype(np.float32) / 255.0, (0, 0), s)
    soft = np.clip(soft * 1.3, 0, 1)  # el centro queda opaco, solo se difumina el borde
    return hard, soft


def control_image(lmk68_crop, size):
    """Imagen de condición en el formato "openpose face" del ControlNet:
    fondo negro y un punto blanco (radio 3) por landmark, más las pupilas."""
    canvas = np.zeros((size, size, 3), np.uint8)
    pts = lmk68_crop[:, :2]
    pupils = np.stack([pts[36:42].mean(0), pts[42:48].mean(0)])
    for x, y in np.concatenate([pts, pupils]):
        cv2.circle(canvas, (int(x), int(y)), 3, (255, 255, 255), thickness=-1)
    return canvas
