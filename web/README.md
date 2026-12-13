# **App web: anonimización selectiva de caras**

Aplicación web local con el **Modelo 2** (SD 1.5 Inpainting + ControlNet OpenPose + filtro selectivo ArcFace + ajuste de color en Lab). Es independiente de `app_web/` (Gradio): el backend lleva su propia copia del paquete en `backend/src/anon_api/core/`.

```text
web/
├── backend/     FastAPI + uv: detecta caras y anonimiza en segundo plano
│   ├── src/anon_api/main.py      rutas de la API
│   ├── src/anon_api/engine.py    carga de modelos, sesiones y trabajos
│   ├── src/anon_api/settings.py  configuración (.env)
│   ├── src/anon_api/core/        Modelo 2 (copia adaptada a MPS y checkpoints locales)
│   └── tests/                    prueba extremo a extremo en modo dummy
└── frontend/    Next.js + Tailwind + Motion + Sonner: una pantalla en 3 pasos
```

## **Cómo arrancarla**

1. **Backend** (terminal 1):
   ```bash
   cd web/backend
   cp .env.example .env      # pon aquí las rutas de tus checkpoints
   uv sync
   uv run anon-api           # http://127.0.0.1:8000  (docs en /docs)
   ```
2. **Frontend** (terminal 2):
   ```bash
   cd web/frontend
   npm install
   npm run dev               # http://localhost:3000
   ```
3. Abre `http://localhost:3000`. La pastilla de arriba a la derecha indica si los modelos están cargando, listos o si ha habido un error.

Para probar solo la interfaz sin cargar Stable Diffusion: `ANON_DUMMY=true uv run anon-api` (detecta caras de verdad con InsightFace pero sustituye la generación por un emborronado).

## **Backend en Colab (GPU)**

En un Mac con 8 GB cada cara tarda minutos. Para la demo, el backend puede correr en una T4 de Colab y el frontend seguir en local:

1. Abre `web/colab_backend.ipynb` en Colab con GPU y ejecútalo entero. Clona la rama indicada en `BRANCH` (tiene que estar subida a GitHub) o usa un zip de `web/backend` en Drive. Al final imprime una URL `https://….trycloudflare.com`.
2. En tu ordenador:
   ```bash
   cd web/frontend
   BACKEND_URL=https://….trycloudflare.com npm run dev
   ```
3. Abre `http://localhost:3000`; la pastilla debe decir **Listo · CUDA**.

`BACKEND_URL` se lee al arrancar `npm run dev` (con `npm run build` se fija al compilar). Si Colab se desconecta, la URL del túnel cambia y hay que reiniciar el frontend con la nueva.

## **Checkpoints**

En `backend/.env`:

| Variable | Valor |
|---|---|
| `ANON_INPAINT_MODEL` | carpeta de diffusers, fichero `.safetensors`/`.ckpt` o id de Hugging Face (por defecto `stable-diffusion-v1-5/stable-diffusion-inpainting`) |
| `ANON_CONTROLNET_MODEL` | igual, para `lllyasviel/control_v11p_sd15_openpose` |
| `ANON_INSIGHTFACE_ROOT` | carpeta que contiene `models/buffalo_l` (por defecto `~/.insightface`; se descarga sola si no está) |
| `ANON_LOCAL_ONLY` | `true` para no descargar nada de Internet |
| `ANON_DEVICE` | `auto` (cuda → mps → cpu), `cuda`, `mps` o `cpu` |
| `ANON_STEPS` | pasos del muestreador (30 por defecto; 20 acelera bastante en Mac) |

En Apple Silicon se usa `mps` con `float16` y *attention slicing* para que quepa en 8 GB de memoria unificada.

## **API**

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/api/health` | estado: modelos cargados, dispositivo, errores |
| `POST` | `/api/detect` | sube la foto (`multipart`, campo `image`); devuelve las caras con caja, edad, sexo y posible menor |
| `GET` | `/api/sessions/{id}/image` | foto normalizada (orientación EXIF aplicada) para dibujar las cajas |
| `POST` | `/api/jobs` | lanza la anonimización: caras elegidas, correcciones de edad/sexo/rasgos, método, semilla y etiqueta |
| `GET` | `/api/jobs/{id}` | progreso cara a cara e informe (similitud ArcFace, anónima o no) |
| `GET` | `/api/jobs/{id}/image` | PNG final con metadatos IPTC de IA (`?download=true` para descargar) |

Next reenvía `/api/*` al backend (`BACKEND_URL`, por defecto `http://127.0.0.1:8000`), así que no hace falta configurar CORS en local.

## **Pruebas**

```bash
cd web/backend && uv run pytest -q
```
