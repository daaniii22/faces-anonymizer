"""Pruebas rapidas en CPU con un generador falso (sin GPU ni Stable Diffusion)"""
import os

import cv2
import numpy as np

from anonimizador import Anonymizer, Config, FaceTools
from anonimizador.baselines import APPLY
from anonimizador.generator import DummyGenerator
from anonimizador.geometry import make_crop

import insightface

# Foto de grupo de ejemplo incluida en insightface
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
    # Las caras no seleccionadas quedan igual
    x0, y0, x1, y1 = faces[-1].bbox.astype(int)
    assert np.array_equal(out[y0:y1, x0:x1], img[y0:y1, x0:x1])
    # La identidad original no cambia al medir
    emb = faces[0].normed_embedding.copy()
    tools.embedding_at(out, faces[0])
    assert np.allclose(emb, faces[0].normed_embedding)


def test_baselines():
    tools = FaceTools()
    img = cv2.imread(FOTO)
    face = tools.detect(img)[0]
    for name, fn in APPLY.items():
        out = fn(img, face, Config())
        assert out.shape == img.shape and not np.array_equal(out, img), name


def test_correcciones_de_edad_y_sexo():
    """Al corregir edad o sexo, el prompt y la tabla reflejan el cambio"""
    from types import SimpleNamespace
    from anonimizador.postprocess import choose
    from anonimizador.prompts import build_prompt
    from app import leer_tabla

    face = SimpleNamespace(age=23.0, sex="F")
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

    # Sin termino de edad, gana la candidata con mejor pose aunque difiera de la estimacion inicial
    scores = [dict(detected=True, sim=0.1, age_err=2, sex_ok=True, nme=0.30),
              dict(detected=True, sim=0.1, age_err=15, sex_ok=True, nme=0.05)]
    assert choose(scores, 0.3)[0] == 0
    assert choose(scores, 0.3, use_age=False)[0] == 1
