"""Métricas de la evaluación.

Privacidad   similitud ArcFace entre la persona original y lo que queda en la
             foto, medida en la posición original de la cara (como haría un
             atacante que sabe dónde estaba). Tasa de reidentificación: % de
             caras por encima del umbral de "misma persona".
Naturalidad  % de caras que el detector sigue viendo como cara, y FID/KID de los
             recortes de cara frente a caras reales.
Atributos    error de edad (años), acierto de género y NME de los 106
             landmarks (pose y expresión), normalizado por la distancia entre ojos.
"""
import cv2
import numpy as np

from .faces import similarity


def evaluate_face(tools, anon_img, face):
    emb = tools.embedding_at(anon_img, face)
    row = dict(sim=similarity(face.normed_embedding, emb))
    f = tools.match(anon_img, face.bbox)
    row["detected"] = f is not None
    if f is None:
        row.update(age_err=np.nan, sex_ok=np.nan, nme=np.nan)
        return row
    iod = float(np.linalg.norm(face.kps[0] - face.kps[1])) + 1e-6
    row.update(
        age_err=abs(float(f.age) - float(face.age)),
        sex_ok=float(f.sex == face.sex),
        nme=float(np.linalg.norm(f.landmark_2d_106 - face.landmark_2d_106, axis=1).mean() / iod),
    )
    return row


def face_crop(img, face, size=256, margin=1.3):
    """Recorte cuadrado de la cara para FID/KID."""
    x0, y0, x1, y1 = face.bbox
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, margin * max(x1 - x0, y1 - y0)
    M = np.float32([[size / s, 0, size / 2 - cx * size / s], [0, size / s, size / 2 - cy * size / s]])
    return cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REFLECT_101)


def calibrate_threshold(embeddings, far=1e-3):
    """Umbral de 'misma persona': percentil (1 - far) de la similitud entre
    pares de caras reales distintas. Con far=0,001, solo 1 de cada 1.000 pares
    de personas distintas lo supera."""
    E = np.stack(embeddings)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    S = E @ E.T
    sims = S[np.triu_indices(len(E), k=1)]
    return float(np.quantile(sims, 1 - far))


class InceptionScores:
    """FID y KID con torchmetrics (igual que en la práctica 2)."""

    def __init__(self, n_fake, n_real=None, device=None):
        import torch
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fid = FrechetInceptionDistance(feature=2048, reset_real_features=False).to(self.device)
        sub = min(100, n_fake, n_real or n_fake)
        self.kid = KernelInceptionDistance(subset_size=max(2, sub),
                                           reset_real_features=False).to(self.device)

    def _t(self, crops_bgr):
        x = np.stack([c[:, :, ::-1] for c in crops_bgr]).transpose(0, 3, 1, 2)
        return self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device)

    def add_real(self, crops):
        for i in range(0, len(crops), 64):
            t = self._t(crops[i:i + 64])
            self.fid.update(t, real=True)
            self.kid.update(t, real=True)

    def score(self, fake_crops):
        self.fid.reset()
        self.kid.reset()
        for i in range(0, len(fake_crops), 64):
            t = self._t(fake_crops[i:i + 64])
            self.fid.update(t, real=False)
            self.kid.update(t, real=False)
        kid_mean, kid_std = self.kid.compute()
        return float(self.fid.compute()), float(kid_mean), float(kid_std)
