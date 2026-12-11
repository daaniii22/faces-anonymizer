"""Interfaz web (Gradio): subes una foto, eliges qué caras ocultar y cómo.

La edad y el sexo de cada cara los estima InsightFace, que falla mucho con
niños, adolescentes y mayores. Por eso salen en una tabla editable: el
usuario marca qué caras ocultar y corrige edad o sexo si están mal, y la
cara nueva se genera con lo corregido.

En Kaggle o Colab:  build_app(anonymizer).launch(share=True)
"""
import os
import tempfile
from dataclasses import replace

import cv2
import gradio as gr
import numpy as np

from anonimizador import Config, likely_minors
from anonimizador.figures import numbered
from anonimizador.postprocess import AVISO, save_png_with_disclosure
from anonimizador.prompts import quien

METODOS = {
    "Caras sintéticas (nuestro método)": "generativo",
    "Emborronado": "emborronado",
    "Pixelado": "pixelado",
    "Emoji": "emoji",
}
METODOS_DANI = {
    "Método de Dani (Blended Latent)": "dani",
    "Comparar: nuestro vs Dani (misma foto, mismas caras)": "comparar",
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
    """De la tabla editada a (caras elegidas, correcciones por cara)."""
    if hasattr(rows, "values"):            # gradio devuelve un DataFrame de pandas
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


def lado_a_lado(a, b, titulos):
    """Dos versiones de la foto, una al lado de la otra, con su título encima."""
    h = 48
    out = []
    for img, t in zip((a, b), titulos):
        bar = np.full((h, img.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, t, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
        out.append(np.vstack([bar, img]))
    sep = np.full((out[0].shape[0], 12, 3), 255, np.uint8)
    return np.hstack([out[0], sep, out[1]])


def medir(tools, out, faces, report):
    """Similitud ArcFace en la posición original y si se sigue viendo una cara,
    medido igual para cualquier método (sobre la foto final)."""
    from anonimizador.metrics import evaluate_face
    for r in report:
        m = evaluate_face(tools, out, faces[r["cara"] - 1])
        r.update(similitud=round(float(m["sim"]), 3), detectada=bool(m["detected"]),
                 anonima=bool(m["detected"] and m["sim"] < 0.30))
    return report


def build_app(anonymizer, cfg=Config(), dani=None):
    """dani: instancia de anonimizador.dani.DaniBlendedLatent (opcional). Si se
    pasa, la app ofrece también su método y la comparación de los dos."""
    metodos = dict(METODOS)
    if dani is not None:
        metodos.update(METODOS_DANI)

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
            msg = (f"{len(faces)} caras · {len(menores)} posibles menores ya marcadas. "
                   "La edad y el sexo son estimaciones y fallan con niños y mayores: "
                   "corrígelos aquí antes de anonimizar.")
        return vis, gr.update(value=tabla_inicial(faces, menores), label=msg), faces

    def anonimizar(image, faces, tabla, metodo, seed, etiqueta):
        if image is None or not faces:
            raise gr.Error("Sube una foto y pulsa «Detectar caras» primero.")
        selected, attrs = leer_tabla(tabla, len(faces))
        if not selected:
            raise gr.Error("Marca al menos una cara en la columna «Ocultar».")
        bgr = image[:, :, ::-1].copy()
        method = metodos[metodo]
        run_cfg = replace(cfg, seed=int(seed), label=bool(etiqueta))
        tools = anonymizer.tools
        if method == "dani":
            out, report = dani.anonymize(bgr, faces, selected, attrs, int(seed), bool(etiqueta), tools)
        elif method == "comparar":
            nuestro, r1 = anonymizer.anonymize(bgr, faces, selected, replace(run_cfg, label=False),
                                               "generativo", attrs)
            medir(tools, nuestro, faces, r1)
            suyo, r2 = dani.anonymize(bgr, faces, selected, attrs, int(seed), False, tools)
            for r in r1:
                r["metodo"] = "Nuestro (inpainting + control de identidad)"
            if etiqueta:
                from anonimizador.postprocess import add_badge
                nuestro, suyo = add_badge(nuestro), add_badge(suyo)
            out = lado_a_lado(nuestro, suyo, ["Nuestro metodo", "Metodo de Dani"])
            report = r1 + r2
        else:
            out, report = anonymizer.anonymize(bgr, faces, selected, run_cfg, method, attrs)
        path = os.path.join(tempfile.mkdtemp(), "foto_anonimizada.png")
        save_png_with_disclosure(out, path, report)
        return out[:, :, ::-1], informe(report, method), path

    with gr.Blocks(title="Anonimizador de caras") as demo:
        gr.Markdown("## Anonimización estética de caras\n"
                    "Sustituye las caras que elijas (por ejemplo, las de menores) por caras de "
                    "personas que no existen, conservando pose, expresión, edad y luz.\n\n"
                    "1. Sube la foto y pulsa **Detectar caras**. 2. En la tabla, marca qué caras "
                    "ocultar y **corrige la edad o el sexo** si la estimación está mal (también "
                    "puedes añadir rasgos, p. ej. *latino, piel morena, gafas*). 3. **Anonimizar**.")
        faces_state = gr.State([])
        with gr.Row():
            with gr.Column():
                inp = gr.Image(label="Foto", type="numpy")
                btn_det = gr.Button("1. Detectar caras")
                tabla = gr.Dataframe(headers=COLUMNAS, datatype=["number", "bool", "number", "str", "str"],
                                     value=[], interactive=True, static_columns=[0], label="Caras",
                                     column_widths=["10%", "14%", "12%", "18%", "46%"])
                metodo = gr.Radio(list(metodos), value=list(metodos)[0],
                                  label="Cómo ocultarlas (los otros tres son para comparar)")
                with gr.Row():
                    seed = gr.Number(value=0, precision=0, label="Semilla (otra cara)")
                    etiqueta = gr.Checkbox(value=True, label="Etiqueta «caras sintéticas»")
                btn_run = gr.Button("2. Anonimizar", variant="primary")
            with gr.Column():
                numeradas = gr.Image(label="Caras detectadas (en rojo, posibles menores)", interactive=False)
                out = gr.Image(label="Resultado", interactive=False)
                fichero = gr.File(label="Descargar PNG (con metadatos de IA)")
                rep = gr.Markdown()
        gr.Markdown(f"<small>{AVISO} Si publicas la foto, indícalo (AI Act, art. 50).</small>")
        btn_det.click(detectar, [inp], [numeradas, tabla, faces_state])
        btn_run.click(anonimizar, [inp, faces_state, tabla, metodo, seed, etiqueta], [out, rep, fichero])
    return demo


def informe(report, method):
    if method == "comparar":
        return informe_comparacion(report)
    if method not in ("generativo", "dani"):
        return f"Ocultadas {len(report)} caras con **{method}**."
    lines = ["| Cara | Cara nueva pedida al modelo | Similitud con la original | ¿Anónima? | Tiempo |",
             "|---|---|---|---|---|"]
    for r in report:
        sim = "—" if r["similitud"] is None else f"{r['similitud']:.2f}"
        pedida = quien(r["edad_pedida"], r["sexo_pedido"]) + (" (corregida)" if r["corregida"] else "")
        lines.append(f"| {r['cara']} | {pedida} | {sim} | {'sí' if r['anonima'] else 'revisar'} | "
                     f"{r['segundos']} s |")
    return "\n".join(lines) + "\n\nSimilitud ArcFace: por debajo de 0,30 se considera otra persona."


def informe_comparacion(report):
    lines = ["| Cara | Método | Cara nueva pedida | Similitud con la original | ¿Anónima? | ¿Se ve como cara? | Tiempo |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(report, key=lambda r: (r["cara"], r["metodo"] != report[0]["metodo"])):
        pedida = quien(r["edad_pedida"], r["sexo_pedido"])
        lines.append(f"| {r['cara']} | {r['metodo']} | {pedida} | {r['similitud']:.2f} | "
                     f"{'sí' if r['anonima'] else 'no'} | {'sí' if r['detectada'] else 'no'} | {r['segundos']} s |")
    lines += ["", "| Método | Similitud media (↓) | Caras anónimas | Se ven como cara | Tiempo medio por cara |",
              "|---|---|---|---|---|"]
    for m in dict.fromkeys(r["metodo"] for r in report):
        rs = [r for r in report if r["metodo"] == m]
        lines.append(f"| {m} | {np.mean([r['similitud'] for r in rs]):.2f} | "
                     f"{sum(r['anonima'] for r in rs)}/{len(rs)} | {sum(r['detectada'] for r in rs)}/{len(rs)} | "
                     f"{np.mean([r['segundos'] for r in rs]):.1f} s |")
    return ("\n".join(lines) + "\n\nLas dos versiones reciben las mismas caras y la misma edad y sexo. "
            "La similitud se mide igual en las dos: ArcFace en la posición original de cada cara, sobre "
            "la foto final (por debajo de 0,30 se considera otra persona). Una sola foto no basta para "
            "decidir: para eso está la evaluación con 200 caras.")


if __name__ == "__main__":
    from anonimizador import Anonymizer, FaceTools
    from anonimizador.generator import DiffusionFaceGenerator
    build_app(Anonymizer(DiffusionFaceGenerator(), FaceTools())).launch(share=True)
