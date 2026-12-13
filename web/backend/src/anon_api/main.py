"""API REST del anonimizador selectivo de caras"""
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .engine import Engine
from .settings import settings

engine = Engine(settings)

Method = Literal["generativo", "modelo1", "comparar", "emborronado", "pixelado", "emoji"]


@asynccontextmanager
async def lifespan(_app):
    # Los modelos tardan en cargar: se cargan en segundo plano y /api/health informa
    threading.Thread(target=_safe_load, daemon=True).start()
    yield


def _safe_load():
    try:
        engine.load()
    except Exception:
        pass


app = FastAPI(title="Anonimizador de caras", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["*"], allow_headers=["*"],
)


# Esquemas
class FaceOut(BaseModel):
    index: int
    bbox: list[float]          # x0, y0, x1, y1 en pixeles de la foto normalizada
    score: float
    age: int
    sex: Literal["F", "M"]
    likely_minor: bool


class DetectOut(BaseModel):
    session_id: str
    width: int
    height: int
    faces: list[FaceOut]


class FaceRequest(BaseModel):
    index: int
    age: int | None = Field(None, ge=1, le=100)
    sex: Literal["F", "M"] | None = None
    extra: str = Field("", max_length=200)


class JobRequest(BaseModel):
    session_id: str
    faces: list[FaceRequest] = Field(min_length=1)
    method: Method = "generativo"
    seed: int = 0
    label: bool = True


class JobOut(BaseModel):
    id: str
    status: str
    method: str
    total: int
    done: int
    current: int | None
    phase: str | None
    variants: list[str]
    report: list[dict]
    error: str | None
    elapsed: float


def _ready():
    if engine.anonymizer is None:
        detail = engine.load_error or "Los modelos todavia se estan cargando"
        raise HTTPException(503, detail)


def _job_out(job) -> JobOut:
    end = job.finished or __import__("time").time()
    return JobOut(id=job.id, status=job.status, method=job.method, total=job.total,
                  done=job.done, current=job.current, phase=job.phase,
                  variants=job.variants, report=job.report, error=job.error,
                  elapsed=round(end - job.started, 1))


# Rutas
@app.get("/api/health")
def health():
    return engine.status()


@app.post("/api/detect", response_model=DetectOut)
async def detect(image: UploadFile = File(...)):
    _ready()
    data = await image.read()
    if not data:
        raise HTTPException(400, "Imagen vacia")
    try:
        s = await run_in_threadpool(engine.detect, data)
    except Exception as e:
        raise HTTPException(400, f"No se pudo leer la imagen: {e}") from e
    h, w = s.image.shape[:2]
    faces = [FaceOut(index=i, bbox=[round(float(v), 1) for v in f.bbox],
                     score=round(float(f.det_score), 3), age=int(f.age), sex=f.sex,
                     likely_minor=i in s.minors)
             for i, f in enumerate(s.faces)]
    return DetectOut(session_id=s.id, width=w, height=h, faces=faces)


@app.get("/api/sessions/{sid}/image")
def session_image(sid: str):
    s = engine.session(sid)
    if s is None:
        raise HTTPException(404, "Sesion no encontrada")
    return Response(s.png, media_type="image/png")


@app.post("/api/jobs", response_model=JobOut, status_code=202)
def create_job(req: JobRequest):
    _ready()
    s = engine.session(req.session_id)
    if s is None:
        raise HTTPException(404, "Sesion caducada: vuelve a subir la foto")
    selected, attrs = [], {}
    for f in req.faces:
        if not 0 <= f.index < len(s.faces):
            raise HTTPException(422, f"Cara {f.index + 1} no existe")
        selected.append(f.index)
        a = {"extra": f.extra.strip()}
        if f.age is not None:
            a["age"] = f.age
        if f.sex is not None:
            a["sex"] = f.sex
        attrs[f.index] = a
    job = engine.submit(s, sorted(set(selected)), attrs, req.method, req.seed, req.label)
    return _job_out(job)


@app.get("/api/jobs/{jid}", response_model=JobOut)
def get_job(jid: str):
    job = engine.jobs.get(jid)
    if job is None:
        raise HTTPException(404, "Trabajo no encontrado")
    return _job_out(job)


@app.get("/api/jobs/{jid}/image")
def job_image(jid: str, variant: str | None = None, download: bool = False):
    job = engine.jobs.get(jid)
    variant = variant or (job.variants[-1] if job else None)
    if job is None or variant not in job.outputs:
        raise HTTPException(404, "Resultado no disponible")
    name = {"modelo1": "modelo1", "generativo": "modelo2"}.get(variant, variant)
    headers = {"Content-Disposition": f'attachment; filename="foto_anonimizada_{name}.png"'} if download else {}
    return Response(job.outputs[variant], media_type="image/png", headers=headers)


def run():
    import uvicorn
    uvicorn.run("anon_api.main:app", host="127.0.0.1", port=8000)
