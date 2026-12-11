"""Detección y análisis de caras con InsightFace (modelos buffalo_l).

Un solo paquete preentrenado da todo lo que necesitamos de cada cara:
caja, 5 puntos clave, 68 y 106 landmarks, edad, género y el vector de
identidad de ArcFace (512 números).
"""
import numpy as np


class FaceTools:
    def __init__(self, det_size=640, providers=None):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=providers or ["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        self.recognizer = self.app.models["recognition"]

    def detect(self, img_bgr, min_score=0.5):
        """Caras ordenadas de izquierda a derecha (así se numeran en la interfaz)."""
        faces = [f for f in self.app.get(img_bgr) if f.det_score >= min_score]
        return sorted(faces, key=lambda f: f.bbox[0])

    def match(self, img_bgr, ref_bbox, min_iou=0.3):
        """Cara detectada en img que más se solapa con ref_bbox (o None)."""
        best, best_iou = None, min_iou
        for f in self.app.get(img_bgr):
            i = iou(f.bbox, ref_bbox)
            if i > best_iou:
                best, best_iou = f, i
        return best

    def embedding_at(self, img_bgr, face):
        """Vector de identidad de la zona donde estaba `face`, aunque ya no se
        detecte una cara (por ejemplo, tras emborronar). Es lo que haría un
        atacante que sabe dónde estaba la cara."""
        from insightface.app.common import Face
        # Ojo: recognizer.get() sobrescribe face.embedding, así que le pasamos
        # una copia con solo los 5 puntos clave para no perder el original.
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
    """Índices de las caras que parecen de menores. El corte es 20 y no 18
    porque la edad estimada falla varios años: mejor marcar de más y que el
    usuario desmarque. Es solo una sugerencia; la decisión es del usuario."""
    return [i for i, f in enumerate(faces) if float(f.age) < max_age]


def describe(face):
    sexo = "mujer" if face.sex == "F" else "hombre"
    return f"{sexo}, ~{int(face.age)} años"
