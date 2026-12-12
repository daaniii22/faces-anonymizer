"""Interfaz web en Gradio: sube una foto, elige que caras ocultar y ajusta edad o sexo"""
import os
import tempfile
from dataclasses import replace

import gradio as gr

from anonimizador import Config, likely_minors
from anonimizador.postprocess import AVISO, numbered, save_png_with_disclosure
from anonimizador.prompts import quien

METODOS = {
    "Caras sinteticas (inpainting + filtro selectivo)": "generativo",
    "Emborronado": "emborronado",
    "Pixelado": "pixelado",
    "Emoji": "emoji",
}
COLUMNAS = ["Cara", "Ocultar", "Edad", "Sexo", "Rasgos extra (opcional)"]


def tabla_inicial(faces, menores):
    return [[i + 1, i in menores, int(f.age), "mujer" if f.sex == "F" else "hombre", ""]
            for i, f in enumerate(faces)]


def _bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "sí", "si", "x", "yes")
    return bool(v)


def _sexo(v):
    v = str(v).strip().lower()
    return "F" if v.startswith(("mujer", "niña", "nina", "chica", "f")) else "M"


def leer_tabla(rows, n_faces):
    """Extrae de la tabla editada los indices elegidos y las correcciones por cara"""
    if hasattr(rows, "values"):  # Gradio devuelve un DataFrame de pandas
        rows = rows.values.tolist()
    selected, attrs = [], {}
    for r in rows or []:
        try:
            i = int(float(r[0])) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= i < n_faces or not _bool(r[1]):
            continue
        selected.append(i)
        a = {"sex": _sexo(r[3]), "extra": str(r[4] or "").strip()}
        try:
            a["age"] = max(1, min(100, int(round(float(r[2])))))
        except (TypeError, ValueError):
            pass
        attrs[i] = a
    return sorted(set(selected)), attrs


def build_app(anonymizer, cfg=Config()):
    metodos = dict(METODOS)

    def detectar(image):
        if image is None:
            return None, gr.update(value=[], label="Caras"), []
        bgr = image[:, :, ::-1].copy()
        faces = anonymizer.detect(bgr)
        menores = likely_minors(faces)
        vis = numbered(bgr, faces, menores)[:, :, ::-1]
        if not faces:
            msg = "No se ha detectado ninguna cara"
        else:
            msg = (f"{len(faces)} caras | {len(menores)} posibles menores marcadas | "
                   "Revisa o corrige edad y sexo antes de anonimizar")
        return vis, gr.update(value=tabla_inicial(faces, menores), label=msg), faces

    def anonimizar(image, faces, tabla, metodo, seed, etiqueta):
        if image is None or not faces:
            raise gr.Error("Sube una foto y pulsa Detectar caras primero")
        selected, attrs = leer_tabla(tabla, len(faces))
        if not selected:
            raise gr.Error("Marca al menos una cara en la columna Ocultar")
        bgr = image[:, :, ::-1].copy()
        method = metodos[metodo]
        run_cfg = replace(cfg, seed=int(seed), label=bool(etiqueta))
        out, report = anonymizer.anonymize(bgr, faces, selected, run_cfg, method, attrs)
        path = os.path.join(tempfile.mkdtemp(), "foto_anonimizada.png")
        save_png_with_disclosure(out, path, report)
        return out[:, :, ::-1], informe(report, method), path

    with gr.Blocks(title="Anonimizador de caras") as demo:
        gr.Markdown("## **Anonimizacion selectiva de caras**\n"
                    "Sustituye solo las caras que elijas (por ejemplo, menores) por caras "
                    "sinteticas manteniendo pose, expresion, edad aproximada e iluminacion\n\n"
                    "1. Sube la foto y pulsa **1. Detectar caras**\n"
                    "2. Marca en la tabla que caras ocultar y corrige **Edad** o **Sexo** si "
                    "el estimador falla (puedes añadir rasgos como *pelo rizado, gafas*)\n"
                    "3. Pulsa **2. Anonimizar**")
        faces_state = gr.State([])
        with gr.Row():
            with gr.Column():
                inp = gr.Image(label="Foto", type="numpy")
                btn_det = gr.Button("1. Detectar caras")
                tabla = gr.Dataframe(headers=COLUMNAS, datatype=["number", "bool", "number", "str", "str"],
                                     value=[], interactive=True, static_columns=[0], label="Caras",
                                     column_widths=["10%", "14%", "12%", "18%", "46%"])
                metodo = gr.Radio(list(metodos), value=list(metodos)[0],
                                  label="Metodo para ocultar las caras")
                with gr.Row():
                    seed = gr.Number(value=0, precision=0, label="Semilla (otra cara)")
                    etiqueta = gr.Checkbox(value=True, label="Etiqueta «Caras sinteticas (IA)»")
                btn_run = gr.Button("2. Anonimizar", variant="primary")
            with gr.Column():
                numeradas = gr.Image(label="Caras detectadas (en rojo, posibles menores)", interactive=False)
                out = gr.Image(label="Resultado", interactive=False)
                fichero = gr.File(label="Descargar PNG (con metadatos de IA)")
                rep = gr.Markdown()
        gr.Markdown(f"<small>{AVISO} | Si publicas la foto, indicalo (AI Act, art. 50)</small>")
        btn_det.click(detectar, [inp], [numeradas, tabla, faces_state])
        btn_run.click(anonimizar, [inp, faces_state, tabla, metodo, seed, etiqueta], [out, rep, fichero])
    return demo


def informe(report, method):
    if method != "generativo":
        return f"Ocultadas {len(report)} caras con **{method}**"
    lines = ["| Cara | Cara nueva pedida al modelo | Similitud con la original | ¿Anonima? | Tiempo |",
             "|---|---|---|---|---|"]
    for r in report:
        sim = "—" if r["similitud"] is None else f"{r['similitud']:.2f}"
        pedida = quien(r["edad_pedida"], r["sexo_pedido"]) + (" (corregida)" if r["corregida"] else "")
        lines.append(f"| {r['cara']} | {pedida} | {sim} | {'si' if r['anonima'] else 'revisar'} | "
                     f"{r['segundos']} s |")
    return "\n".join(lines) + "\n\nSimilitud ArcFace: por debajo de 0,30 se considera otra persona"


if __name__ == "__main__":
    from anonimizador import Anonymizer, FaceTools
    from anonimizador.generator import DiffusionFaceGenerator
    build_app(Anonymizer(DiffusionFaceGenerator(), FaceTools())).launch(share=True)
