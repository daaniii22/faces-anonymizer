"""Deteccion y analisis de caras con InsightFace (buffalo_l)"""
import numpy as np


class FaceTools:
    def __init__(self, det_size=640, providers=None, root=None):
        import os

        from insightface.app import FaceAnalysis

        # root: carpeta que contiene models/buffalo_l (por defecto ~/.insightface)
        root = os.path.expanduser(root or "~/.insightface")
        self.app = FaceAnalysis(
            name="buffalo_l", root=root,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        self.recognizer = self.app.models["recognition"]

    def detect(self, img_bgr, min_score=0.5):
        """Caras ordenadas de izquierda a derecha"""
        faces = [f for f in self.app.get(img_bgr) if f.det_score >= min_score]
        return sorted(faces, key=lambda f: f.bbox[0])

    def match(self, img_bgr, ref_bbox, min_iou=0.3):
        """Cara detectada en img_bgr con mayor solapamiento respecto a ref_bbox"""
        best, best_iou = None, min_iou
        for f in self.app.get(img_bgr):
            i = iou(f.bbox, ref_bbox)
            if i > best_iou:
                best, best_iou = f, i
        return best

    def embedding_at(self, img_bgr, face):
        """Vector de identidad en la zona original aunque ya no se detecte cara"""
        from insightface.app.common import Face
        # Copia de kps para que recognizer.get() no sobrescriba face.embedding
        emb = self.recognizer.get(img_bgr, Face(kps=face.kps.copy()))
        return emb / (np.linalg.norm(emb) + 1e-8)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-8)


def similarity(e1, e2):
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8))


def likely_minors(faces, max_age=20):
    """Indices de caras que parecen de menores (corte en 20 por margen de error del estimador)"""
    return [i for i, f in enumerate(faces) if float(f.age) < max_age]


def describe(face):
    sexo = "mujer" if face.sex == "F" else "hombre"
    return f"{sexo}, ~{int(face.age)} años"
