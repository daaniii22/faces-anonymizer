# **Aplicación web: anonimización selectiva de caras**

Interfaz web en **Gradio** basada en el modelo 2 (`diffusion/model2_inpainting.ipynb`). Detecta los rostros de una fotografía, permite elegir cuáles ocultar (y corregir edad, sexo o añadir rasgos en una tabla editable) y los sustituye por caras sintéticas manteniendo pose, expresión, edad aproximada e iluminación.

## **Cómo funciona**

```text
foto ─► 1. detectar caras (InsightFace buffalo_l) ─► 2. tabla editable (ocultar, edad, sexo, rasgos)
     ─► por cada cara elegida:
        3. recorte 2.2x + mascara convexa (68 landmarks) + mapa OpenPose
        4. prompt con edad y sexo (corregidos si el usuario los edito)
        5. Stable Diffusion 1.5 Inpainting + ControlNet OpenPose -> 1 candidata inicial
        6. filtro selectivo de identidad: si se detecta y ArcFace < 0.30 se acepta; si falla, genera hasta 2 rondas de 4 candidatas y elige la mejor en pose y atributos
        7. ajuste de color en espacio Lab + pegado suave
     ─► 8. etiqueta visible + metadatos PNG IPTC (AI Act, art. 50)
```

| Pieza | Modelo preentrenado |
|---|---|
| Generación (inpainting) | `stable-diffusion-v1-5/stable-diffusion-inpainting` |
| Pose y expresión | `lllyasviel/control_v11p_sd15_openpose` |
| Detección, landmarks, edad, sexo e identidad | InsightFace `buffalo_l` (SCRFD, 68/106 landmarks, `genderage`, ArcFace R50) |

## **Estructura**

```text
app_web/
├── app.py                  interfaz web en Gradio
├── launch_app.ipynb        lanzador para Google Colab o Kaggle (clona el repo y abre Gradio)
├── requirements.txt        dependencias minimas de la aplicacion
├── anonimizador/
│   ├── __init__.py
│   ├── config.py           parametros del modelo y rutas de Hugging Face
│   ├── faces.py            deteccion, atributos e identidad (InsightFace)
│   ├── geometry.py         recortes, mascaras y mapa de puntos OpenPose
│   ├── prompts.py          construccion del prompt de atributos
│   ├── generator.py        SD 1.5 Inpainting + ControlNet (y DummyGenerator para pruebas)
│   ├── postprocess.py      filtro de identidad, color_fix en Lab, recuadros, etiqueta y PNG IPTC
│   ├── baselines.py        emborronado, pixelado y emoji
│   └── pipeline.py         flujo completo (Anonymizer)
└── tests/
    └── test_cpu.py         pruebas en CPU sin GPU
```

## **Cómo probarla en Google Colab o Kaggle**

1. Sube los últimos cambios a la rama `main` de GitHub (`git push`) para que el lanzador clone la versión actual
2. Sube `app_web/launch_app.ipynb` a Google Colab o Kaggle
3. Activa una **GPU T4** (en Kaggle también *Internet → On*; la P100 no es compatible con el PyTorch actual de Kaggle)
4. Ejecuta todas las celdas; la última muestra un enlace temporal `...gradio.live`
5. En la web: sube una foto → pulsa **1. Detectar caras** → marca en la tabla qué caras ocultar y corrige edad o sexo si hace falta (sobre todo en menores) → pulsa **2. Anonimizar** y descarga el PNG
6. Al terminar, pulsa **Stop** en la celda de Gradio y desconecta/elimina el entorno para cerrar el enlace y dejar de consumir GPU

## **Pruebas en CPU (sin GPU)**

```bash
cd app_web
pip install -r requirements.txt pytest
python -m pytest tests/ -q
```

## **Limitaciones conocidas**

- **Edad y sexo en menores:** el estimador `genderage` de InsightFace (`96×96`) falla con frecuencia en niños, adolescentes y personas mayores; por eso la interfaz muestra edad y sexo en una tabla editable donde manda lo que indique el usuario
- **Caras pequeñas o perfiles extremos:** por debajo de ~40 px o en giros muy pronunciados pierde precisión la detección de landmarks
- **Contexto fuera de la cara:** el pelo exterior, la ropa y el entorno no se modifican
