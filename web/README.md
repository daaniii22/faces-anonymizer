# **App web: anonimización selectiva de caras**

Sube una foto de grupo, elige qué caras ocultar y la app las sustituye por caras sintéticas de personas que no existen, manteniendo pose, expresión e iluminación. Permite usar cada uno de los dos modelos de la práctica, **compararlos** sobre las mismas caras o aplicar los métodos clásicos (blur, pixelado, emoji).

| | Modelo 1 · Blended Latent | Modelo 2 · Inpainting |
|---|---|---|
| Notebook | `diffusion_v2/model1_blended_latent.ipynb` | `diffusion_v2/model2_inpainting.ipynb` |
| Generador | SD 1.5 con bucle DDIM propio que mezcla en cada paso la cara nueva con el fondo original | SD 1.5 Inpainting |
| Control de pose | ControlNet MediaPipe Face (malla de 478 puntos) | ControlNet OpenPose (68 landmarks) |
| Máscara | Óvalo facial de MediaPipe | Landmarks de InsightFace con frente |
| Privacidad | Una generación por cara | Filtro ArcFace: regenera si la cara nueva se parece demasiado (similitud ≥ 0,30) |
| Color | Mezcla en el espacio latente | Ajuste de tono en Lab con el anillo exterior |

La app es independiente de `app_web/` (Gradio): el backend lleva su propia copia de los dos modelos, adaptada a Apple Silicon (MPS) y a pesos guardados en disco.

## **Estructura**

```text
web/
├── README.md
├── colab_backend.ipynb           backend en una GPU de Colab con túnel ngrok
├── backend/                      FastAPI + uv
│   ├── .env.example              configuración (cópialo a .env)
│   ├── src/anon_api/
│   │   ├── main.py               rutas de la API
│   │   ├── engine.py             carga de modelos, fotos subidas y cola de trabajos
│   │   ├── settings.py           variables ANON_*
│   │   └── core/
│   │       ├── faces.py          InsightFace: detección, edad, sexo, ArcFace
│   │       ├── model1.py         Modelo 1 completo
│   │       ├── pipeline.py       Modelo 2: recorte, filtro y pegado
│   │       ├── generator.py      Modelo 2: carga de SD Inpainting + ControlNet
│   │       ├── geometry.py, prompts.py, postprocess.py, config.py
│   │       └── baselines.py      blur, pixelado y emoji
│   └── tests/test_api.py         prueba extremo a extremo en modo prueba
└── frontend/                     Next.js + Tailwind + Motion + Sonner
    └── src/
        ├── app/page.tsx          pantalla única en 3 pasos
        ├── app/api/[...path]/    proxy de /api/* al backend elegido
        ├── api/client.ts         cliente de la API
        └── components/           subida, selector de caras, deslizador, informe, estado
```

## **Requisitos**

- Python con [uv](https://docs.astral.sh/uv/) y Node.js 20 o superior.
- Unos 6 GB libres para los pesos (se guardan en `checkpoints/huggingface/`, fuera de git).
- Para que vaya rápido, una GPU NVIDIA. En un Mac con Apple Silicon funciona, pero cada cara tarda minutos; para la demo usa Colab.

## **Uso**

### **Opción A: todo en tu ordenador**

1. **Backend** (terminal 1):
   ```bash
   cd web/backend
   cp .env.example .env
   uv sync
   uv run anon-api
   ```
   La primera vez descarga los pesos. Queda escuchando en `http://127.0.0.1:8000` (documentación en `/docs`).
2. **Frontend** (terminal 2):
   ```bash
   cd web/frontend
   npm install
   npm run dev
   ```
3. Abre `http://localhost:3000`. La pastilla de arriba a la derecha indica si los modelos están cargando, listos o si hay un error.

### **Opción B: backend en Colab (recomendada para la demo)**

1. En Colab, crea una vez el secreto `NGROK_TOKEN` (icono de la llave) con tu authtoken de ngrok y dale acceso al notebook.
2. Abre `web/colab_backend.ipynb` con GPU T4 y ejecútalo entero. Clona la rama de `BRANCH` (tiene que estar en GitHub) o usa un zip de `web/backend` en Drive (`DRIVE_ZIP`). Carga los dos modelos y la última celda imprime la URL de ngrok.
3. En tu ordenador arranca solo el frontend (`npm run dev`), pulsa la pastilla de estado, pega la URL y pulsa **Conectar**. Debe pasar a **Listo · CUDA**.

La URL se guarda en el navegador. **Usar local** vuelve al backend de tu ordenador. Si Colab se desconecta, pega la URL nueva.

### **En la web**

1. **Subir:** arrastra una foto. Se detectan las caras y los posibles menores salen marcados por defecto.
2. **Elegir caras:** pulsa sobre cada cara (o usa el interruptor de la lista). Puedes corregir la edad y el sexo que pedirá el modelo y añadir rasgos en inglés. Elige el método:
   - **Modelo 1** o **Modelo 2**: caras sintéticas con ese modelo.
   - **Comparar**: pasa las mismas caras por los dos modelos con la misma semilla y los mismos pasos.
   - **Blur**, **Pixelado**, **Emoji**: métodos clásicos de referencia.
3. **Resultado:** deslizador antes/después e informe por cara con la similitud ArcFace entre la cara original y la de la foto final (por debajo de 0,30 se considera otra persona) y el tiempo. En **Comparar** puedes enfrentar Modelo 1 ↔ Modelo 2 u Original ↔ cada modelo, y ves un resumen por modelo (caras anónimas, similitud media, tiempo por cara). **Otra semilla** repite con caras distintas y cada resultado se descarga en PNG.

Las fotos generadas llevan una etiqueta visible «Caras sintéticas (IA)» (desactivable) y metadatos IPTC que indican que la imagen se ha modificado con IA, como pide el art. 50 del AI Act.

## **Cómo funciona por dentro**

- El navegador solo habla con Next. La ruta `frontend/src/app/api/[...path]/route.ts` reenvía `/api/*` al backend elegido (cookie `backend_url`, o `BACKEND_URL`, o `http://127.0.0.1:8000`) y añade la cabecera que salta el aviso de ngrok. Por eso no hace falta CORS.
- El backend carga InsightFace y el Modelo 2 al arrancar, en segundo plano. El Modelo 1 se carga la primera vez que se pide (`ANON_MODEL1_PRELOAD=true` lo carga al arrancar) y reutiliza el CLIP y el VAE del Modelo 2, que son los mismos pesos.
- Las anonimizaciones van a una cola con un único hilo y se procesan cara a cara, así la web muestra el progreso. La web consulta el estado cada segundo.
- En **Comparar**, la similitud se mide igual para los dos modelos: ArcFace sobre la cara que hay en la foto final.

## **Configuración**

Variables en `backend/.env` (todas con prefijo `ANON_`; ver `.env.example`):

| Variable | Para qué |
|---|---|
| `INPAINT_MODEL`, `CONTROLNET_MODEL` | Pesos del Modelo 2: id de Hugging Face, carpeta de diffusers o fichero `.safetensors`/`.ckpt` |
| `MODEL1_SD_MODEL`, `MODEL1_CONTROLNET` | Pesos del Modelo 1 |
| `MODEL1_PRELOAD` | Cargar el Modelo 1 al arrancar en vez de en la primera petición |
| `CACHE_DIR` | Dónde se guardan los pesos descargados (`../../checkpoints/huggingface`) |
| `LOCAL_ONLY` | `true` para no descargar nada (cuando ya están los pesos) |
| `DEVICE`, `DTYPE` | `auto` elige cuda → mps → cpu y fp16 en GPU |
| `STEPS` | Pasos de difusión de los dos modelos (30; en un Mac, 20 va bastante más rápido) |
| `WARMUP` | Generación en vacío al arrancar para que la primera petición no tarde de más |
| `DUMMY` | `true` para probar la interfaz sin Stable Diffusion (emborrona en vez de generar) |

## **API**

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/api/health` | Estado: modelos cargados, dispositivo, pasos, estado del Modelo 1 |
| `POST` | `/api/detect` | Sube la foto (`multipart`, campo `image`) y devuelve las caras con caja, edad, sexo y posible menor |
| `GET` | `/api/sessions/{id}/image` | Foto normalizada (orientación EXIF aplicada) sobre la que se dibujan las cajas |
| `POST` | `/api/jobs` | Lanza el trabajo: caras, correcciones, `method` (`modelo1`, `generativo` = Modelo 2, `comparar`, `emborronado`, `pixelado`, `emoji`), semilla y etiqueta |
| `GET` | `/api/jobs/{id}` | Progreso, modelo en curso e informe por cara |
| `GET` | `/api/jobs/{id}/image?variant=…` | PNG final de cada variante (`modelo1`, `generativo`…); `&download=true` para descargar |

## **Pruebas**

```bash
cd web/backend
uv run pytest -q
```

Recorre la API completa en modo prueba con todos los métodos, incluido **Comparar**.

## **Problemas frecuentes**

- **«Backend apagado»:** el backend local no está arrancado o la URL de Colab ha caducado. Pulsa la pastilla y pega la URL nueva o pulsa **Usar local**.
- **Modelo 1 con error en `/api/health`:** el Modelo 2 sigue funcionando. El error aparece al abrir el panel de la pastilla, y en Colab también en `/content/backend.log`.
- **Muy lento en Mac:** es la memoria (8 GB no llegan para SD con el navegador abierto). Baja `ANON_STEPS` a 20 o usa Colab.
- **«No space left on device»:** los pesos ocupan unos 5,4 GB en `checkpoints/huggingface/`.
