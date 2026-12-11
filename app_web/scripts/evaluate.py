"""Evaluación desde la terminal.

python scripts/evaluate.py --images /kaggle/input/celebamaskhq --out resultados --n 200
python scripts/evaluate.py --images ejemplos --out prueba --n 5 --n-ref 5 --dummy   # sin GPU
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anonimizador import FaceTools  # noqa: E402
from anonimizador.evaluation import run_evaluation  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--images", required=True)
p.add_argument("--out", default="resultados")
p.add_argument("--n", type=int, default=200)
p.add_argument("--n-ref", type=int, default=500)
p.add_argument("--steps", type=int, default=30)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--dummy", action="store_true", help="generador falso, para probar sin GPU")
a = p.parse_args()

tools = FaceTools()
if a.dummy:
    import cv2
    from anonimizador.generator import DummyGenerator
    donors = [cv2.resize(cv2.imread(f), (512, 512)) for f in sorted(glob.glob(os.path.join(a.images, "*.jpg")))[:20]]
    gen = DummyGenerator(donors)
else:
    from anonimizador.generator import DiffusionFaceGenerator
    gen = DiffusionFaceGenerator()

summary = run_evaluation(a.images, a.out, gen, tools, n=a.n, n_ref=a.n_ref, steps=a.steps, seed=a.seed)
print(summary.round(3).to_string())
