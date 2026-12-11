"""Lo que se hace hoy: emborronar, pixelar o tapar con un emoji.
Se aplican a la misma zona que el método generativo, para comparar igual."""
import cv2
import numpy as np

from .geometry import face_masks, make_crop, paste


def _region(img, face, cfg):
    crop, patch = make_crop(img, face, cfg.crop_scale, cfg.size)
    hard, soft = face_masks(crop.to_crop(face.landmark_3d_68), cfg.size,
                            cfg.forehead, cfg.mask_dilate, cfg.feather)
    return crop, patch, hard, soft


def blur(img, face, cfg):
    crop, patch, hard, soft = _region(img, face, cfg)
    blurred = cv2.GaussianBlur(patch, (0, 0), cfg.size / 25)
    return paste(img, blurred, soft, crop)


def pixelate(img, face, cfg, blocks=10):
    crop, patch, hard, soft = _region(img, face, cfg)
    small = cv2.resize(patch, (blocks * 3, blocks * 3), interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (cfg.size, cfg.size), interpolation=cv2.INTER_NEAREST)
    return paste(img, pix, (hard > 127).astype(np.float32), crop)


def emoji(img, face, cfg):
    """Cara sonriente dibujada (sin imágenes externas)."""
    crop, patch, hard, soft = _region(img, face, cfg)
    s = cfg.size
    ys, xs = np.nonzero(hard)
    cx, cy = int(xs.mean()), int(ys.mean())
    r = int(0.55 * max(xs.max() - xs.min(), ys.max() - ys.min()))
    out = patch.copy()
    cv2.circle(out, (cx, cy), r, (40, 200, 255), -1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), r, (20, 120, 200), max(2, r // 25), cv2.LINE_AA)
    for dx in (-0.35, 0.35):
        cv2.ellipse(out, (int(cx + dx * r), int(cy - 0.2 * r)), (r // 10, r // 6), 0, 0, 360, (40, 40, 60), -1, cv2.LINE_AA)
    cv2.ellipse(out, (cx, int(cy + 0.15 * r)), (int(0.5 * r), int(0.35 * r)), 0, 20, 160, (40, 40, 60), max(3, r // 12), cv2.LINE_AA)
    alpha = np.zeros((s, s), np.float32)
    cv2.circle(alpha, (cx, cy), r + max(2, r // 25), 1.0, -1, cv2.LINE_AA)
    return paste(img, out, alpha, crop)


APPLY = {"emborronado": blur, "pixelado": pixelate, "emoji": emoji}
