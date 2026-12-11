# Anonimización estética y selectiva de caras

Práctica final de **Métodos Generativos** (ETSISI-UPM).

Cuando se publica una foto de grupo y alguien no quiere salir (o hay menores), lo habitual es
taparle la cara con un emoji o emborronarla, que estropea la foto y llama la atención. Esta
herramienta detecta las caras, deja **elegir cuáles ocultar** y las sustituye por **caras
sintéticas de personas que no existen**, conservando pose, expresión, edad aproximada y luz.

No entrenamos un modelo desde cero: partimos de modelos preentrenados y nuestra aportación son
las piezas que los adaptan al problema, medidas una a una (ablación).

## Qué hay en esta rama (`brian/app-web`)

- **App web (Gradio)**: subes una foto, detecta las caras, eliges en una tabla cuáles tapar (y
  puedes corregir edad y sexo) y las sustituye por caras sintéticas. Control de identidad: genera
  4 candidatas y solo acepta una si ArcFace ya no la reconoce como la misma persona.
- **Comparación con el método de Dani** (`anonimizador/dani.py`, adaptado de `model_blended_latent`):
  en la app, opción *Comparar*, las dos versiones lado a lado con las mismas caras y métricas.
- **Estado**: la edad y el sexo salen de InsightFace, que falla con menores (ver *Limitaciones*).
  Por eso de momento hay que revisar la tabla antes de anonimizar.

Para probarla: *Ejecutarlo en Kaggle*, más abajo.

## Cómo funciona

```
foto ─► 1. detectar caras (InsightFace) ─► 2. elegir cuáles
     ─► por cada cara:
        3. recorte + máscara de la cara (a partir de 68 landmarks)
        4. prompt con edad y género estimados                  [mejora: atributos]
        5. Stable Diffusion 1.5 inpainting + ControlNet         [mejora: pose y expresión]
           de landmarks → N caras candidatas
        6. control de identidad: ArcFace descarta las que se   [mejora: anonimato garantizado]
           parecen a la persona original y elige la que mejor
           conserva edad, género y landmarks
        7. corrección de color con el entorno y bordes suaves   [mejora: integración]
     ─► 8. etiqueta "caras sintéticas" + metadatos IPTC         [transparencia, AI Act art. 50]
```

| Pieza | Modelo preentrenado | Tipo de modelo |
|---|---|---|
| Generar la cara | `stable-diffusion-v1-5/stable-diffusion-inpainting` | Difusión latente: VAE + U-Net + Transformer (CLIP) |
| Conservar pose y expresión | `lllyasviel/control_v11p_sd15_openpose` | ControlNet (copia del encoder de la U-Net) |
| Detección, landmarks, edad, género | InsightFace `buffalo_l` (SCRFD, 2d106, 1k3d68, genderage) | CNN |
| Identidad | InsightFace `buffalo_l` (ArcFace R50) | CNN |

## Estructura

```
anonimizador/
  config.py       parámetros y configuraciones de la ablación
  faces.py        detección, atributos e identidad (InsightFace)
  geometry.py     recortes, máscara de la cara, imagen de landmarks para el ControlNet
  prompts.py      prompt con atributos
  generator.py    Stable Diffusion inpainting + ControlNet (y un generador falso para pruebas)
  postprocess.py  control de identidad, corrección de color, etiqueta y metadatos
  baselines.py    emborronado, pixelado y emoji
  pipeline.py     el pipeline completo
  metrics.py      métricas (identidad, detección, edad, género, landmarks, FID/KID)
  evaluation.py   evaluación y ablación
  figures.py      figuras para el informe
app.py            interfaz web (Gradio)
notebooks/        notebooks autocontenidos para Kaggle
ejemplos/         pon aquí vuestras fotos de prueba (con permiso de quien sale)
scripts/          evaluación por terminal y generador de notebooks
tests/            pruebas en CPU con un generador falso
```

## Ejecutarlo en Kaggle

1. Sube `app_web/notebooks/01_demo_y_app.ipynb` (*Create → Import Notebook*). Lleva dentro todo el código.
2. *Settings → Accelerator → GPU T4 x2* e *Internet → On*. (La P100 ya no funciona con el PyTorch de Kaggle.)
3. *Run All* (la primera vez descarga unos 7 GB de modelos). Al final aparece un enlace
   `...gradio.live` con la interfaz, que funciona mientras el notebook siga abierto.

Para la evaluación, `notebooks/02_evaluacion.ipynb` con el dataset **CelebAMask-HQ** añadido
como input. Unos 35 s por imagen: con `N = 200`, unas 2 horas. Para dejarlo corriendo en segundo
plano: *Save Version → Save & Run All*.

Los notebooks llevan dentro todo el código. Si cambias algo en `anonimizador/`, regenera los
notebooks con `python scripts/build_notebooks.py`.

## Métricas

| Qué | Métrica | Mejor |
|---|---|---|
| Privacidad | Similitud ArcFace con la persona original, medida en la posición original de la cara | ↓ |
| Privacidad | % reidentificadas: similitud por encima del umbral de "misma persona" (calibrado con caras reales, FAR = 0,1 %) | ↓ |
| Naturalidad | % de caras que el detector sigue viendo como cara | ↑ |
| Naturalidad | FID y KID de los recortes de cara frente a caras reales | ↓ |
| Atributos | Error de edad (años), acierto de género, NME de 106 landmarks (pose y expresión) | ↓ / ↑ / ↓ |
| Coste | Segundos por cara | ↓ |

## Limitaciones

- Solo se cambia la cara: el pelo, la ropa, el cuerpo y el contexto pueden seguir identificando
  a alguien que conozca a la persona.
- Las caras de perfil o muy pequeñas (< 40 px) salen peor.
- La edad y el género los estima un modelo pequeño (InsightFace `genderage`, entrada de 96×96 px) que falla mucho con niños, adolescentes y personas mayores: en una foto familiar de prueba con 9 caras (5 menores) el error medio fue de 11 años, no marcó a ningún menor y se equivocó de sexo en 3 caras. Por eso la interfaz muestra edad y sexo en una tabla editable y la cara nueva se genera con lo que indique el usuario; cuando se corrige una cara, el estimador deja de usarse para elegir su candidata.
- Las caras generadas son contenido sintético: si se publica la foto, hay que indicarlo
  (AI Act, art. 50). Por eso la herramienta añade una etiqueta visible y metadatos IPTC.

## Licencias de los modelos

- Stable Diffusion 1.5: CreativeML OpenRAIL-M.
- ControlNet v1.1: OpenRAIL.
- Modelos de InsightFace: solo uso académico y no comercial.

## Pruebas sin GPU

```
pip install -r requirements.txt
python -m pytest tests/ -q
python scripts/evaluate.py --images carpeta_con_fotos --out prueba --n 5 --n-ref 5 --dummy
```

## Comparación con el método de Dani

`anonimizador/dani.py` adapta el notebook de Dani (`faces-anonymizer/model_blended_latent`) con el
mismo algoritmo y parámetros: malla de MediaPipe, ControlNet MediaPipe Face y Stable Diffusion 1.5 con
Blended Latent Diffusion (una cara por persona, sin control de identidad). En la app y en el notebook
de demo se puede elegir su método o **comparar los dos** sobre la misma foto: reciben las mismas caras
y la misma edad y sexo, y la similitud ArcFace se mide igual en los dos (sobre la foto final).
