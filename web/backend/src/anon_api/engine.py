"""Carga de modelos, sesiones de fotos y trabajos de anonimizacion en segundo plano"""
import io
import threading
import time
import uuid
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageOps

from .core import Anonymizer, Config, FaceTools, likely_minors
from .core.postprocess import add_badge, save_png_with_disclosure
from .settings import Settings


@dataclass
class Session:
    id: str
    image: np.ndarray          # BGR, ya orientada y reescalada
    faces: list
    minors: list
    png: bytes                 # Foto normalizada para que el navegador coincida con las cajas


@dataclass
class Job:
    id: str
    session_id: str
    method: str
    total: int
    status: str = "queued"     # queued | running | done | error
    done: int = 0
    current: int | None = None
    report: list = field(default_factory=list)
    error: str | None = None
    png: bytes | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None


def decode_image(data: bytes, max_side: int) -> np.ndarray:
    """Lee la imagen aplicando la orientacion EXIF y limitando su tamaño"""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.asarray(img)[:, :, ::-1].copy()


def encode_png(bgr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(bgr[:, :, ::-1]).save(buf, format="PNG")
    return buf.getvalue()


class Engine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.cfg = Config(steps=settings.steps)
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.lock = threading.Lock()
        # Un solo hilo: la GPU solo genera una cara a la vez
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.anonymizer: Anonymizer | None = None
        self.load_error: str | None = None
        self.loading = False

    # Modelos
    def load(self):
        self.loading = True
        try:
            s = self.settings
            tools = FaceTools(root=s.insightface_root)
            if s.dummy:
                from .core.generator import DummyGenerator
                gen = DummyGenerator()
            else:
                from .core.generator import DiffusionFaceGenerator
                gen = DiffusionFaceGenerator(s.inpaint_model, s.controlnet_model,
                                             s.device, s.dtype, s.local_only,
                                             s.cache_dir and str(Path(s.cache_dir).expanduser()))
            if not s.dummy and s.warmup:
                self._warmup(gen)
            self.anonymizer = Anonymizer(gen, tools)
        except Exception as e:  # Se muestra en /api/health
            self.load_error = f"{type(e).__name__}: {e}"
            raise
        finally:
            self.loading = False

    def _warmup(self, gen):
        """Genera una vez en vacio: en MPS la primera llamada compila los kernels y tarda minutos"""
        size = self.cfg.size
        blank = np.full((size, size, 3), 128, np.uint8)
        mask = np.zeros((size, size), np.uint8)
        mask[size // 4: 3 * size // 4, size // 4: 3 * size // 4] = 255
        cfg = replace(self.cfg, steps=2)
        gen.generate(blank, mask, np.zeros_like(blank), "a face", "", cfg, n=1, seed=0)

    def status(self):
        gen = self.anonymizer.gen if self.anonymizer else None
        return dict(
            ready=self.anonymizer is not None,
            loading=self.loading,
            error=self.load_error,
            dummy=self.settings.dummy,
            device=getattr(gen, "device", None),
            dtype=getattr(gen, "dtype", None),
            inpaint_model=getattr(gen, "model_id", None),
            controlnet_model=getattr(gen, "controlnet_id", None),
            steps=self.cfg.steps,
            queued=sum(j.status in ("queued", "running") for j in self.jobs.values()),
        )

    # Sesiones
    def detect(self, data: bytes) -> Session:
        img = decode_image(data, self.settings.max_side)
        faces = self.anonymizer.detect(img)
        s = Session(uuid.uuid4().hex, img, faces, likely_minors(faces), encode_png(img))
        with self.lock:
            self.sessions[s.id] = s
            while len(self.sessions) > self.settings.max_sessions:
                self.sessions.popitem(last=False)
        return s

    def session(self, sid: str) -> Session | None:
        return self.sessions.get(sid)

    # Trabajos
    def submit(self, session: Session, selected, attrs, method, seed, label) -> Job:
        job = Job(uuid.uuid4().hex, session.id, method, len(selected))
        with self.lock:
            self.jobs[job.id] = job
            while len(self.jobs) > 50:
                self.jobs.popitem(last=False)
        self.worker.submit(self._run, job, session, selected, attrs, method, seed, label)
        return job

    def _run(self, job, session, selected, attrs, method, seed, label):
        job.status = "running"
        try:
            cfg = replace(self.cfg, seed=int(seed), label=False)
            out = session.image.copy()
            for i in selected:
                job.current = i
                # Una cara cada vez para poder informar del progreso
                out, rep = self.anonymizer.anonymize(out, session.faces, [i], cfg, method, attrs)
                job.report += rep
                job.done += 1
            if label and method == "generativo" and selected:
                out = add_badge(out)
            buf = io.BytesIO()
            save_png_with_disclosure(out, buf, job.report)
            job.png = buf.getvalue()
            job.status = "done"
        except Exception as e:
            job.status, job.error = "error", f"{type(e).__name__}: {e}"
        finally:
            job.current = None
            job.finished = time.time()
