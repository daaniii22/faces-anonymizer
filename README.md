# **Anonimización selectiva de caras**

Práctica final de **Métodos Generativos** (ETSISI-UPM).

El proyecto sustituye únicamente las caras elegidas de una fotografía (por ejemplo, menores o personas que no desean aparecer) por rostros sintéticos inexistentes, conservando pose, expresión, edad aproximada e iluminación.

## **Estructura del repositorio**

```text
faces-anonymizer/
├── model_GAN_inpainting.ipynb        GAN condicional de referencia (U-Net + PatchGAN + pérdida FaceNet)
├── diffusion/
│   ├── preprocessing.ipynb           prepara data.zip (250 caras de CelebA-HQ + group_photos)
│   ├── model1_blended_latent.ipynb   Modelo 1: SD 1.5 base + bucle DDIM + Blended Latent + MediaPipe
│   ├── model2_inpainting.ipynb       Modelo 2: SD 1.5 Inpainting + OpenPose + filtro selectivo ArcFace + color_fix Lab
│   └── evaluation_independent.ipynb  segunda fase de evaluación con auditores independientes (MTCNN/FaceNet, CLIP y KID facial)
├── web/
│   ├── backend/                      API FastAPI (uv) con Modelo 1, Modelo 2, modo Comparar y baselines clásicos
│   ├── frontend/                     interfaz web en Next.js (subida, selección de caras, deslizador e informe por cara)
│   ├── colab_backend.ipynb           lanzador del backend en Google Colab con túnel ngrok
│   └── README.md                     guía completa de instalación, configuración y endpoints de la API
├── reporte/                          memoria de la práctica en LaTeX (main.tex y main.pdf)
├── group_photos/                     fotografías de grupo reales para pruebas cualitativas
├── Presentacion.pdf                  diapositivas de la presentación final
└── Presentacion.odp                  fuente editable de la presentación
```

## **Modelos y evaluación**

1. **GAN de referencia (`model_GAN_inpainting.ipynb`):**
   - U-Net condicional (`128×128`) + discriminador PatchGAN entrenada desde cero con pérdida LSGAN, L1, VGG16 y margen de identidad FaceNet (`< 0.30`), evaluada bajo el mismo protocolo que los modelos de difusión.
2. **Modelo 1 (`diffusion/model1_blended_latent.ipynb`):**
   - Implementa paso a paso un bucle DDIM determinista (`eta = 0`) con *Blended Latent Diffusion* sobre Stable Diffusion 1.5 y ControlNet MediaPipe Face.
   - Explica la arquitectura completa, el papel de cada componente, las ablaciones de hiperparámetros (`control_scale`, `strength`, pasos) y el protocolo de evaluación (`ArcFace CosSim`, `Anon Rate`, `FaceDet %`, `Landmark NME`, `Bg L1`, `KID`).
3. **Modelo 2 (`diffusion/model2_inpainting.ipynb`):**
   - Parte del mismo protocolo (`val_eval = 50` y un subconjunto aleatorio reproducible de `test_eval = 100` con `SEED = 1234`) e introduce cuatro cambios sobre el Modelo 1:
     1. UNet de `9` canales (`stable-diffusion-inpainting`) con `UniPCMultistepScheduler` en lugar de mezcla latente manual.
     2. Eliminación de la heurística `"warm tone"` del prompt y ajuste cromático en espacio **Lab** (`color_fix`).
     3. Unificación de detección, máscara y control OpenPose con los `68` landmarks de InsightFace (sin MediaPipe), limitando el recorte al tamaño de la imagen sin relleno en espejo.
     4. Filtro selectivo de identidad: genera `1` candidata inicial y, solo si falla la detección o supera `0.30` en ArcFace, genera hasta `2` rondas extra de `4` candidatas y elige la mejor en pose y atributos.
4. **Evaluación independiente (`diffusion/evaluation_independent.ipynb`):**
   - Segunda fase sobre las caras generadas por ambos modelos de difusión usando detectores y reconocedores externos (`MTCNN` + `FaceNet`), umbrales calibrados al 1 % de falsa aceptación, reidentificación rank-1, concordancia de edad con `CLIP` y `KID` calculado únicamente sobre la región facial.

## **Aplicación web (`web/`)**

Aplicación web con backend en **FastAPI** y frontend en **Next.js** que permite ejecutar el **Modelo 1**, el **Modelo 2**, el **modo Comparar** (ambos modelos sobre las mismas caras con igual semilla y pasos) y los métodos clásicos de referencia (*blur*, pixelado y emoji), añadiendo etiqueta visible y metadatos PNG IPTC conforme al art. 50 del AI Act.

### **Cómo arrancarla**

- **En local:**
  1. Backend (`web/backend`): copia `.env.example` a `.env` y ejecuta `uv sync && uv run anon-api` (escucha en `http://127.0.0.1:8000`).
  2. Frontend (`web/frontend`): ejecuta `npm install && npm run dev` y abre `http://localhost:3000`.
- **Con backend en Google Colab (recomendado sin GPU NVIDIA local):**
  1. Abre [`web/colab_backend.ipynb`](web/colab_backend.ipynb) en Colab con GPU T4, configura el secreto `NGROK_TOKEN` y ejecuta todas las celdas para obtener la URL pública de `ngrok`.
  2. Arranca solo el frontend en local (`npm run dev`), pulsa la pastilla de estado arriba a la derecha, pega la URL y pulsa **Conectar**.

Consulta todos los detalles de configuración, variables `ANON_*` y endpoints en [`web/README.md`](web/README.md).
