# **Anonimización selectiva de caras**

Práctica final de **Métodos Generativos** (ETSISI-UPM).

El proyecto sustituye únicamente las caras elegidas de una fotografía (por ejemplo, menores o personas que no desean aparecer) por rostros sintéticos inexistentes, conservando pose, expresión, edad aproximada e iluminación.

## **Estructura del repositorio**

```text
faces-anonymizer/
├── diffusion/
│   ├── preprocessing.ipynb          prepara data.zip (250 caras de CelebA-HQ + group_photos)
│   ├── model1_blended_latent.ipynb  Modelo 1: SD 1.5 base + bucle DDIM + Blended Latent + MediaPipe
│   └── model2_inpainting.ipynb      Modelo 2: SD 1.5 Inpainting + OpenPose + filtro selectivo ArcFace + color_fix Lab
├── app_web/
│   ├── launch_app.ipynb             lanzador para Colab/Kaggle (clona el repo y abre Gradio)
│   ├── app.py                       interfaz web Gradio basada en el Modelo 2
│   ├── anonimizador/                paquete Python del Modelo 2
│   ├── tests/                       pruebas en CPU con DummyGenerator
│   └── requirements.txt
└── group_photos/                    fotografias de grupo reales para pruebas cualitativas
```

## **Progresión de los modelos de difusión**

1. **Modelo 1 (`diffusion/model1_blended_latent.ipynb`):**
   - Implementa paso a paso un bucle DDIM determinista (`eta = 0`) con *Blended Latent Diffusion* sobre Stable Diffusion 1.5 y ControlNet MediaPipe Face
   - Explica la arquitectura completa, el papel de cada componente, las ablaciones de hiperparámetros (`control_scale`, `strength`, pasos) y el protocolo de evaluación (`ArcFace CosSim`, `Anon Rate`, `FaceDet %`, `Landmark NME`, `Bg L1`, `KID`)
2. **Modelo 2 (`diffusion/model2_inpainting.ipynb`):**
   - Parte del mismo protocolo (`val_eval = 50` y un subconjunto aleatorio reproducible de `test_eval = 100` con `SEED = 1234`) e introduce cuatro cambios sobre el Modelo 1:
     1. UNet de `9` canales (`stable-diffusion-inpainting`) con `UniPCMultistepScheduler` en lugar de mezcla latente manual
     2. Eliminación de la heurística `"warm tone"` del prompt (causante del tono rojizo) y ajuste cromático en espacio **Lab** (`color_fix`)
     3. Unificación de detección, máscara y control OpenPose con los `68` landmarks de InsightFace (sin MediaPipe), limitando el recorte al tamaño de la imagen sin relleno en espejo
     4. Filtro selectivo de identidad: genera `1` candidata inicial y, solo si falla la detección o supera `0.30` en ArcFace, genera hasta `2` rondas extra de `4` candidatas y elige la mejor en pose y atributos

## **Aplicación web (`app_web/`)**

La aplicación web empaqueta exactamente el **Modelo 2** en el paquete `anonimizador/` y ofrece una interfaz en Gradio (`app.py`) con etiqueta visible y metadatos de transparencia (AI Act, art. 50).

### **Cómo lanzar y usar la aplicación web (Colab o Kaggle)**

1. Sube los últimos cambios a la rama `main` de GitHub (`git push`) para que el lanzador clone la versión actual
2. Abre o sube [`app_web/launch_app.ipynb`](app_web/launch_app.ipynb) en **Google Colab** (*Entorno de ejecución → GPU T4*) o **Kaggle** (*Accelerator → GPU T4 x2*, *Internet → On*)
3. Ejecuta todas las celdas: el notebook clona el repositorio, instala `app_web/requirements.txt`, carga los modelos y abre un enlace temporal `...gradio.live`
4. En la web:
   - Sube una foto y pulsa **1. Detectar caras**
   - Revisa la tabla editable: marca qué caras ocultar, corrige edad o sexo si el estimador falla (sobre todo en menores) o añade rasgos opcionales
   - Pulsa **2. Anonimizar** para ver el resultado, revisar la similitud ArcFace y descargar el PNG con metadatos
5. Al terminar, pulsa **Stop** en la última celda y desconecta/elimina el entorno para cerrar el enlace y dejar de consumir GPU
