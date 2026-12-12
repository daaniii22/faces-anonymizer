"""Recortes, mascaras e imagen de control a partir de los 68 landmarks de InsightFace"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Crop:
    x0: int       # Esquina superior izquierda en la foto original
    y0: int
    side: int     # Lado del recorte en pixeles originales
    size: int     # Lado del recorte reescalado que entra al modelo

    @property
    def scale(self):
        return self.size / self.side

    def to_crop(self, pts):
        return (np.asarray(pts, np.float32)[:, :2] - [self.x0, self.y0]) * self.scale


def face_height(lmk68):
    brows = lmk68[17:27, :2].mean(0)
    return float(np.linalg.norm(lmk68[8, :2] - brows))


def make_crop(img, face, crop_scale, size):
    """Recorte cuadrado desplazado hacia arriba sin salirse de la imagen para evitar reflejos"""
    lmk = face.landmark_3d_68[:, :2]
    h = face_height(face.landmark_3d_68)
    cx, cy = lmk[:, 0].mean(), lmk[:, 1].mean() - 0.25 * h
    H, W = img.shape[:2]
    side = max(1, min(int(round(crop_scale * 1.6 * h)), min(H, W)))
    x0 = int(np.clip(round(cx - side / 2), 0, W - side))
    y0 = int(np.clip(round(cy - side / 2), 0, H - side))
    crop = Crop(x0, y0, side, size)
    patch = img[y0:y0 + side, x0:x0 + side]
    return crop, cv2.resize(patch, (size, size), interpolation=cv2.INTER_CUBIC if side < size else cv2.INTER_AREA)


def paste(img, patch, alpha, crop):
    """Pega el parche en la imagen original usando la mascara suave"""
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
    """Devuelve la mascara dura para inpainting y la mascara suave para el pegado"""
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
    soft = np.clip(soft * 1.3, 0, 1)  # Centro opaco y borde suavizado
    return hard, soft


def control_image(lmk68_crop, size):
    """Mapa de puntos blancos para ControlNet OpenPose Face a partir de 68 landmarks y pupilas"""
    canvas = np.zeros((size, size, 3), np.uint8)
    pts = lmk68_crop[:, :2]
    pupils = np.stack([pts[36:42].mean(0), pts[42:48].mean(0)])
    for x, y in np.concatenate([pts, pupils]):
        cv2.circle(canvas, (int(x), int(y)), 3, (255, 255, 255), thickness=-1)
    return canvas
