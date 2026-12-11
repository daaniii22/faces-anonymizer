"""Genera los notebooks de Kaggle autocontenidos (el código del paquete va
dentro con %%writefile, así no hay que subir nada más que el notebook).

python scripts/build_notebooks.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["anonimizador/__init__.py", "anonimizador/config.py", "anonimizador/faces.py",
         "anonimizador/geometry.py", "anonimizador/prompts.py", "anonimizador/generator.py",
         "anonimizador/postprocess.py", "anonimizador/baselines.py", "anonimizador/pipeline.py",
         "anonimizador/metrics.py", "anonimizador/figures.py", "anonimizador/evaluation.py",
         "anonimizador/dani.py", "app.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(cells):
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}}


SETUP = [
    md("""
## 0. Preparación
**En Kaggle:** *Settings → Accelerator → GPU T4 x2* (la P100 ya no la admite el PyTorch de Kaggle)
y *Settings → Internet → On*. La primera vez se descargan unos 5 GB de modelos (2-3 min).
"""),
    code("""
import torch, subprocess
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO HAY GPU: activa la T4 en Settings")
"""),
    code("""
%%capture instalacion
!pip install -q -U diffusers accelerate
!pip install -q insightface onnxruntime gradio torchmetrics torch-fidelity tabulate
# MediaPipe (solo para el método de Dani). Sin dependencias para no tocar el OpenCV de Kaggle
!pip install -q --no-deps mediapipe
!pip install -q "absl-py>=2.3" "flatbuffers>=25.9"
"""),
    code("""
print(instalacion.stdout[-1500:], instalacion.stderr[-1500:])  # por si algo falla al instalar
import diffusers, insightface, gradio, cv2
print("diffusers", diffusers.__version__, "· insightface", insightface.__version__, "· gradio", gradio.__version__,
      "· opencv", cv2.__version__)
try:
    import mediapipe
    print("mediapipe", mediapipe.__version__)
except Exception as e:
    print("mediapipe no disponible (el método de Dani no funcionará):", e)
"""),
    md("""
### Código del proyecto
Las celdas siguientes escriben el paquete `anonimizador/` (el mismo que hay en el repositorio).
"""),
    code("!mkdir -p anonimizador"),
]
for f in FILES:
    SETUP.append(code(f"%%writefile {f}\n" + open(os.path.join(ROOT, f), encoding="utf-8").read()))
SETUP.append(code("""
import sys, importlib
sys.path.insert(0, ".")
import anonimizador
print("paquete listo:", anonimizador.__all__)
"""))

LOAD = [
    md("""
## 1. Cargar los modelos preentrenados
- **InsightFace (buffalo_l)**: detector de caras, landmarks, edad, género e identidad (ArcFace).
- **Stable Diffusion 1.5 inpainting** + **ControlNet OpenPose** (puntos de la cara).
"""),
    code("""
import time, cv2, numpy as np, os
from anonimizador import Anonymizer, Config, FaceTools, ABLACION, describe
from anonimizador.generator import DiffusionFaceGenerator
t = time.time()
tools = FaceTools()
gen = DiffusionFaceGenerator()
an = Anonymizer(gen, tools)
print(f"Modelos cargados en {time.time() - t:.0f} s · inpainting: {gen.model_id}")
"""),
]

DEMO = notebook([
    md("""
# Anonimización estética y selectiva de caras
Detecta las caras de una foto, eliges cuáles ocultar y un modelo de difusión las sustituye
por caras de personas que no existen, conservando pose, expresión, edad aproximada y luz.

Este notebook: demo con una foto de grupo, figuras para el informe e interfaz web (Gradio).
La evaluación completa está en `02_evaluacion`.
"""),
    *SETUP, *LOAD,
    md("""
## 2. Demo con una foto de grupo
Por defecto usa la foto de ejemplo que trae InsightFace. **Para el informe y la presentación,
usad una foto vuestra** (con permiso de los que salen): súbela con *Add Input → Upload* o
arrástrala al panel de archivos y cambia `FOTO`.
"""),
    code("""
import insightface, matplotlib.pyplot as plt
from IPython.display import Image, display
from anonimizador.figures import numbered, before_after, steps_figure
FOTO = os.path.join(os.path.dirname(insightface.__file__), "data", "images", "t1.jpg")
img = cv2.imread(FOTO)
faces = an.detect(img)
for i, f in enumerate(faces):
    print(f"Cara {i + 1}: {describe(f)}")
# En rojo, las que parecen de menores (se marcarán para sustituir)
from anonimizador import likely_minors
plt.figure(figsize=(12, 8)); plt.imshow(numbered(img, faces, likely_minors(faces))[:, :, ::-1]); plt.axis("off"); plt.show()
"""),
    code("""
from anonimizador import likely_minors
menores = [i + 1 for i in likely_minors(faces)]
print("Posibles menores (edad estimada < 20):", menores or "ninguno")
SELECCION = menores or [1, 3]   # números de las caras a ocultar; cámbialo si quieres otras
# La edad y el sexo estimados fallan mucho con niños y mayores. Si están mal,
# corrígelos aquí: {número de cara: (edad, "M" o "F")}. Ej.: {8: (4, "M"), 1: (16, "F")}
CORRECCIONES = {}
cfg = Config(seed=0)         # cambia la semilla para obtener otras caras
elegidas = [i - 1 for i in SELECCION]
attrs = {c - 1: {"age": e, "sex": s} for c, (e, s) in CORRECCIONES.items()}
out, report = an.anonymize(img, faces, elegidas, cfg, attrs=attrs)
import pandas as pd
display(pd.DataFrame(report).drop(columns=["prompt"]))
os.makedirs("figuras", exist_ok=True)
before_after(img, out, faces, elegidas, "figuras/antes_despues.png")
from anonimizador.postprocess import save_png_with_disclosure
save_png_with_disclosure(out, "figuras/foto_anonimizada.png", report)
display(Image("figuras/antes_despues.png"))
"""),
    md("""
### Los pasos del método, para una cara
Recorte → máscara → landmarks para el ControlNet → 4 candidatas con su similitud ArcFace
(✓ si ya no es la misma persona) → resultado con color corregido y bordes difuminados.
"""),
    code("""
_, job = an.anonymize_face(img, faces[elegidas[0]], cfg, attrs.get(elegidas[0]))
steps_figure(img, faces[elegidas[0]], job, "figuras/pasos_metodo.png", cfg.id_threshold)
print("prompt:", job.prompt)
display(Image("figuras/pasos_metodo.png"))
"""),
    md("""
### Comparación con lo que se hace hoy
Misma cara con emborronado, pixelado, emoji y nuestro método.
"""),
    code("""
from anonimizador.metrics import face_crop
from anonimizador.figures import examples_grid
k = elegidas[0]
fila = {"original": face_crop(img, faces[k])}
for m in ["emborronado", "pixelado", "emoji"]:
    fila[m] = face_crop(an.anonymize(img, faces, [k], cfg, m)[0], faces[k])
fila["completo"] = face_crop(out, faces[k])
examples_grid([fila], list(fila), "figuras/comparacion_metodos.png", size=3)
display(Image("figuras/comparacion_metodos.png"))
"""),
    md("""
### Variedad: misma cara, varias semillas
"""),
    code("""
variantes = [face_crop(an.anonymize(img, faces, [k], Config(seed=s, label=False))[0], faces[k]) for s in range(5)]
plt.figure(figsize=(15, 3.2))
for i, v in enumerate([face_crop(img, faces[k])] + variantes):
    plt.subplot(1, 6, i + 1); plt.imshow(v[:, :, ::-1]); plt.axis("off"); plt.title("original" if i == 0 else f"semilla {i - 1}")
plt.tight_layout(); plt.savefig("figuras/variedad_semillas.png", dpi=150); plt.show()
"""),
    md("""
### Método de Dani en la misma foto
Su notebook (`faces-anonymizer/model_blended_latent`) con el mismo algoritmo y parámetros:
malla de MediaPipe + ControlNet MediaPipe Face + SD 1.5 con Blended Latent Diffusion, una cara
por persona. Recibe las mismas caras y la misma edad y sexo que el nuestro, y se mide igual.
Descarga unos 2,5 GB más la primera vez. Si no lo quieres, pon `USAR_DANI = False`.
"""),
    code("""
USAR_DANI = True
dani = None
if USAR_DANI:
    from anonimizador.dani import DaniBlendedLatent
    from app import medir, lado_a_lado, informe_comparacion
    t = time.time()
    dani = DaniBlendedLatent()
    print(f"Modelo de Dani cargado en {time.time() - t:.0f} s")
    nuestro, r1 = an.anonymize(img, faces, elegidas, Config(seed=0, label=False), attrs=attrs)
    medir(tools, nuestro, faces, r1)
    for r in r1:
        r["metodo"] = "Nuestro (inpainting + control de identidad)"
    suyo, r2 = dani.anonymize(img, faces, elegidas, attrs, seed=0, label=False, tools=tools)
    cv2.imwrite("figuras/nuestro_vs_dani.png", lado_a_lado(nuestro, suyo, ["Nuestro metodo", "Metodo de Dani"]))
    display(Image("figuras/nuestro_vs_dani.png"))
    from IPython.display import Markdown
    display(Markdown(informe_comparacion(r1 + r2)))
"""),
    md("""
## 3. Interfaz web
Genera un enlace público temporal (`...gradio.live`) que funciona mientras el notebook esté
abierto. Para la presentación: abre el enlace en el portátil, sube una foto, detecta,
marca caras y pulsa *Anonimizar*. Si has cargado el modelo de Dani, la app ofrece también
su método y la opción **Comparar** (las dos versiones lado a lado, con sus métricas).
"""),
    code("""
from app import build_app
demo = build_app(an, dani=dani)
demo.launch(share=True, debug=False)
"""),
    code("""
!cd /kaggle/working && zip -qr figuras.zip figuras && ls -la figuras
"""),
])

EVAL = notebook([
    md("""
# Evaluación: privacidad, naturalidad y atributos
Compara emborronado, pixelado y emoji con el método generativo, y cada mejora por separado
(ablación): SD básico → + atributos → + ControlNet → + control de identidad → completo.

**Datos:** *Add Input* → busca **CelebAMask-HQ** (por ejemplo `ipythonx/celebamaskhq`).
**Tiempo:** unos 35 s por imagen en una T4 → 200 imágenes ≈ 2 h. Prueba antes con `N = 20`.
Para dejarlo corriendo sin tener la pestaña abierta: *Save Version → Save & Run All*.
"""),
    *SETUP, *LOAD,
    md("""
## 2. Configuración
"""),
    code("""
N = 200          # imágenes de test (empieza con 20 para comprobar que todo va)
N_REF = 500      # caras reales de referencia (umbral de identidad y FID/KID)
STEPS = 30       # pasos de Stable Diffusion
DATOS = "/kaggle/input"
from anonimizador.evaluation import list_images
print(len(list_images(DATOS)), "imágenes encontradas; ejemplo:", list_images(DATOS)[:2])
"""),
    md("""
## 3. Ejecutar la evaluación
"""),
    code("""
from anonimizador.evaluation import run_evaluation
resumen = run_evaluation(DATOS, "resultados", gen, tools, n=N, n_ref=N_REF, steps=STEPS)
resumen.round(3)
"""),
    md("""
## 4. Resultados
- **similitud_id**: ArcFace entre la persona original y lo que queda (menos = más privado).
- **reidentificadas_%**: caras que siguen por encima del umbral de "misma persona" (calibrado con FAR = 0,1 %).
- **detectadas_%**: caras que el detector sigue viendo como cara (más = más natural).
- **error_edad**, **genero_ok_%**, **nme_landmarks**: atributos conservados (pose y expresión en NME).
- **FID / KID**: realismo de los recortes de cara frente a caras reales. La fila *original* es el suelo.
"""),
    code("""
import json, matplotlib.pyplot as plt
from IPython.display import Image, display
print(json.load(open("resultados/config.json")))
for f in ["metricas.png", "privacidad_vs_naturalidad.png", "ejemplos.png", "pasos_metodo.png"]:
    display(Image(f"resultados/{f}"))
"""),
    code("""
print(open("resultados/resumen.md").read())
!cd /kaggle/working && zip -qr resultados.zip resultados && ls -la resultados
"""),
])

os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
for name, nb in [("01_demo_y_app.ipynb", DEMO), ("02_evaluacion.ipynb", EVAL)]:
    with open(os.path.join(ROOT, "notebooks", name), "w", encoding="utf-8") as fh:
        json.dump(nb, fh, ensure_ascii=False, indent=1)
    print("escrito", name, len(nb["cells"]), "celdas")
