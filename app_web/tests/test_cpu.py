"""Prueba rápida en CPU con un generador falso (sin GPU ni Stable Diffusion).

python -m pytest tests/ -q
"""
import os

import cv2
import numpy as np

from anonimizador import Anonymizer, Config, FaceTools
from anonimizador.baselines import APPLY
from anonimizador.generator import DummyGenerator
from anonimizador.geometry import make_crop
from anonimizador.metrics import evaluate_face

import insightface

# Foto de grupo de ejemplo que trae el paquete insightface
FOTO = os.path.join(os.path.dirname(insightface.__file__), "data", "images", "t1.jpg")


def test_pipeline_completo():
    tools = FaceTools()
    img = cv2.imread(FOTO)
    faces = tools.detect(img)
    assert len(faces) >= 2
    donors = [make_crop(img, f, 2.2, 512)[1] for f in faces[1:]]
    an = Anonymizer(DummyGenerator(donors), tools)
    out, report = an.anonymize(img, faces, [0], Config())
    assert out.shape == img.shape
    assert report[0]["candidatas"] >= 1
    # las caras no elegidas no cambian
    x0, y0, x1, y1 = faces[-1].bbox.astype(int)
    assert np.array_equal(out[y0:y1, x0:x1], img[y0:y1, x0:x1])
    # la identidad de la original no se corrompe al medir
    emb = faces[0].normed_embedding.copy()
    evaluate_face(tools, out, faces[0])
    assert np.allclose(emb, faces[0].normed_embedding)


def test_baselines():
    tools = FaceTools()
    img = cv2.imread(FOTO)
    face = tools.detect(img)[0]
    for name, fn in APPLY.items():
        out = fn(img, face, Config())
        assert out.shape == img.shape and not np.array_equal(out, img), name


def test_correcciones_de_edad_y_sexo():
    """Si el usuario corrige edad/sexo, el prompt usa lo corregido y la tabla
    de la interfaz se lee bien."""
    from types import SimpleNamespace
    from anonimizador.postprocess import choose
    from anonimizador.prompts import build_prompt
    from app import leer_tabla

    face = SimpleNamespace(age=23.0, sex="F")          # lo que estimó InsightFace
    assert "25 year old woman" in build_prompt(face)[0]
    p = build_prompt(face, age=4, sex="M", extra="curly hair")[0]
    assert "a 4 year old boy, curly hair" in p and "woman" not in p
    assert "16 year old teenage girl" in build_prompt(face, age=16)[0]

    rows = [[1, True, 16, "mujer", ""], [2, False, 27, "hombre", ""],
            [8, "true", 4, "niño", "rizos"], ["x", True, 1, "", ""]]
    sel, attrs = leer_tabla(rows, n_faces=9)
    assert sel == [0, 7]
    assert attrs[7] == {"sex": "M", "extra": "rizos", "age": 4}
    assert attrs[0]["sex"] == "F"

    # sin el término de edad, gana la candidata con mejor pose aunque el
    # estimador la vea "lejos" de su estimación (errónea) de la original
    scores = [dict(detected=True, sim=0.1, age_err=2, sex_ok=True, nme=0.30),
              dict(detected=True, sim=0.1, age_err=15, sex_ok=True, nme=0.05)]
    assert choose(scores, 0.3)[0] == 0
    assert choose(scores, 0.3, use_age=False)[0] == 1


def test_metodo_dani_recorte_y_prompt():
    """Partes del método de Dani que no necesitan GPU: recorte 1,9x y pegado
    (si la cara generada es igual a la original, la foto no cambia) y prompt."""
    from types import SimpleNamespace
    from anonimizador.dani import DaniBlendedLatent as D
    img = cv2.cvtColor(cv2.imread(FOTO), cv2.COLOR_BGR2RGB)
    face = FaceTools().detect(cv2.imread(FOTO))[0]
    crop, meta = D.crop_face_with_context(img, face.bbox)
    assert crop.shape == (512, 512, 3)
    mask = np.ones((512, 512), np.float32)
    back = D.paste_face_back(img, crop, mask, meta)
    assert np.abs(back.astype(int) - img.astype(int)).mean() < 2
    p = D.build_attribute_prompt(SimpleNamespace(age=4, gender=1), crop)[0]
    assert "a child boy" in p
