"""Figuras para el informe y la presentación."""
import cv2
import matplotlib

try:  # dentro de un notebook no tocamos el backend: si no, plt.show() no muestra nada
    get_ipython  # noqa: B018
except NameError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NOMBRES = {
    "original": "Original", "emborronado": "Emborronado", "pixelado": "Pixelado",
    "emoji": "Emoji", "sd_basico": "SD básico", "+atributos": "+ atributos",
    "+controlnet": "+ ControlNet", "+identidad": "+ control identidad",
    "completo": "Completo (nuestro)",
}
COLOR = {
    "original": "#1B1F24", "emborronado": "#A7A29A", "pixelado": "#8E8981", "emoji": "#75706A",
    "sd_basico": "#B8C8EF", "+atributos": "#8FA8E6", "+controlnet": "#6489DC",
    "+identidad": "#3F6AD3", "completo": "#1F4FB8",
}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def rgb(img):
    return img[:, :, ::-1]


def examples_grid(examples, methods, path, size=2.0):
    rows, cols = len(examples), len(methods)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * size, rows * size + 0.4), squeeze=False)
    for r, ex in enumerate(examples):
        for c, m in enumerate(methods):
            ax = axs[r][c]
            ax.imshow(rgb(ex[m]))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(NOMBRES[m], fontsize=10, loc="center", color=COLOR[m])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ablation_bars(summary, path):
    panels = [
        ("reidentificadas_%", "Reidentificadas (%) · menos es mejor"),
        ("detectadas_%", "Siguen pareciendo una cara (%) · más es mejor"),
        ("FID", "FID de las caras · menos es mejor"),
        ("error_edad", "Error de edad (años) · menos es mejor"),
    ]
    methods = list(summary.index)
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (col, title) in zip(axs.ravel(), panels):
        vals = summary[col].values
        ys = np.arange(len(methods))[::-1]
        ax.barh(ys, np.nan_to_num(vals), color=[COLOR[m] for m in methods], height=0.65)
        for y, v in zip(ys, vals):
            ax.text((0 if np.isnan(v) else v) + np.nanmax(vals) * 0.01, y,
                    "—" if np.isnan(v) else f"{v:.1f}", va="center", fontsize=9)
        ax.set_yticks(ys)
        ax.set_yticklabels([NOMBRES[m] for m in methods])
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, np.nanmax(vals) * 1.15 if np.nanmax(vals) > 0 else 1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def privacy_vs_realism(summary, path):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for m, r in summary.iterrows():
        ax.scatter(r["similitud_id"], r["FID"], s=90, color=COLOR[m], zorder=3,
                   edgecolor="white", linewidth=1.2)
        ax.annotate(NOMBRES[m], (r["similitud_id"], r["FID"]), xytext=(7, 4),
                    textcoords="offset points", fontsize=9.5, color=COLOR[m])
    ax.set_xlabel("Similitud de identidad con la persona original (ArcFace) · menos es más privado")
    ax.set_ylabel("FID de las caras · menos es más natural")
    ax.set_title("Privacidad frente a naturalidad (lo ideal: abajo a la izquierda)", fontsize=11)
    ax.grid(color="#E3E0D8", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def steps_figure(img, face, job, path, thr=0.30):
    cands = job.candidates[:4]
    n = 4 + len(cands)
    fig, axs = plt.subplots(1, n, figsize=(2.3 * n, 2.9))
    over = job.patch.copy()
    m = job.hard > 127
    over[m] = (0.45 * over[m] + 0.55 * np.array([60, 60, 230])).astype(np.uint8)
    final = (job.patch * (1 - job.soft[..., None]) + job.final * job.soft[..., None]).astype(np.uint8)
    tiles = [(job.patch, "1. Recorte"), (over, "2. Máscara"), (job.control, "3. Landmarks\n(ControlNet)")]
    for i, (c, s) in enumerate(zip(cands, job.scores)):
        if s["detected"]:
            ok = "✓" if s["sim"] < thr else "✗"
            lab = f"cand. {i + 1}: sim {s['sim']:.2f} {ok}"
        else:
            lab = f"cand. {i + 1}: sin cara ✗"
        if i == job.chosen:
            lab += "\n(elegida)"
        tiles.append((c, lab))
    tiles.append((final, "5. Resultado\n(color y bordes)"))
    for ax, (t, lab) in zip(axs, tiles):
        ax.imshow(rgb(t))
        ax.set_title(lab, fontsize=9, loc="center")
        ax.axis("off")
    fig.suptitle("4. Candidatas y control de identidad →", x=0.62, y=0.08, fontsize=9, color="#5B6470")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def numbered(img, faces, selected=()):
    """Foto con las caras numeradas (lo que ve el usuario para elegir)."""
    out = img.copy()
    lw = max(2, img.shape[1] // 400)
    for i, f in enumerate(faces):
        x0, y0, x1, y1 = f.bbox.astype(int)
        col = (60, 60, 230) if i in selected else (80, 200, 80)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, lw)
        fs = max(0.6, (x1 - x0) / 90)
        cv2.putText(out, str(i + 1), (x0 + 2, max(0, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, lw + 1, cv2.LINE_AA)
    return out


def before_after(img, out, faces, selected, path):
    fig, axs = plt.subplots(1, 2, figsize=(14, 14 * img.shape[0] / img.shape[1] / 2 + 0.6))
    axs[0].imshow(rgb(numbered(img, faces, selected)))
    axs[0].set_title("Antes (en rojo, las caras elegidas)")
    axs[1].imshow(rgb(out))
    axs[1].set_title("Después")
    for a in axs:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
