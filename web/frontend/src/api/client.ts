// Cliente de la API FastAPI (web/backend). Las rutas /api/* las reenvia Next al backend.

export type Sex = "F" | "M";
export type Method = "generativo" | "modelo1" | "comparar" | "emborronado" | "pixelado" | "emoji";
export type Variant = "modelo1" | "generativo" | "emborronado" | "pixelado" | "emoji";

export const GENERATIVE: Method[] = ["generativo", "modelo1", "comparar"];

export const MODEL_NAMES: Record<string, { short: string; long: string }> = {
  modelo1: { short: "Modelo 1", long: "Blended Latent + ControlNet MediaPipe" },
  generativo: { short: "Modelo 2", long: "Inpainting + OpenPose + filtro ArcFace" },
};

export interface Health {
  ready: boolean;
  loading: boolean;
  error: string | null;
  dummy: boolean;
  device: string | null;
  dtype: string | null;
  inpaint_model: string | null;
  controlnet_model: string | null;
  steps: number;
  queued: number;
  model1: string;
}

export interface Face {
  index: number;
  bbox: [number, number, number, number];
  score: number;
  age: number;
  sex: Sex;
  likely_minor: boolean;
}

export interface Detection {
  session_id: string;
  width: number;
  height: number;
  faces: Face[];
}

export interface FaceRequest {
  index: number;
  age?: number;
  sex?: Sex;
  extra?: string;
}

export interface ReportRow {
  cara: number;
  modelo: Variant;
  similitud_final?: number | null;
  metodo: string;
  anonima?: boolean;
  similitud?: number | null;
  edad_pedida?: number;
  sexo_pedido?: Sex;
  corregida?: boolean;
  candidatas?: number;
  segundos?: number;
}

export interface Job {
  id: string;
  status: "queued" | "running" | "done" | "error";
  method: Method;
  total: number;
  done: number;
  current: number | null;
  phase: string | null;
  variants: Variant[];
  report: ReportRow[];
  error: string | null;
  elapsed: number;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Error ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join(", ");
    } catch {
      if (res.status >= 500) detail = "No se puede contactar con el backend";
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health", { cache: "no-store" }).then((r) => json<Health>(r)),

  detect: (file: File) => {
    const body = new FormData();
    body.append("image", file);
    return fetch("/api/detect", { method: "POST", body }).then((r) => json<Detection>(r));
  },

  createJob: (payload: {
    session_id: string;
    faces: FaceRequest[];
    method: Method;
    seed: number;
    label: boolean;
  }) =>
    fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => json<Job>(r)),

  job: (id: string) => fetch(`/api/jobs/${id}`, { cache: "no-store" }).then((r) => json<Job>(r)),

  sessionImage: (id: string) => `/api/sessions/${id}/image`,
  jobImage: (id: string, variant: Variant, download = false) =>
    `/api/jobs/${id}/image?variant=${variant}${download ? "&download=true" : ""}`,
};

// Misma medida para los dos modelos: ArcFace sobre la foto final
export const THRESHOLD = 0.3;
export function finalSim(r: ReportRow) {
  return r.similitud_final ?? r.similitud ?? null;
}
export function isAnonymous(r: ReportRow) {
  const s = finalSim(r);
  return s == null ? !!r.anonima : s < THRESHOLD;
}

export function describe(age: number, sex: Sex) {
  const f = sex === "F";
  const who = age < 13 ? (f ? "Niña" : "Niño") : age < 18 ? (f ? "Chica" : "Chico") : f ? "Mujer" : "Hombre";
  return `${who}, ${age} años`;
}

// URL del backend elegida en la interfaz (p. ej. ngrok de Colab). Se guarda en una cookie
// que lee el proxy de Next (src/app/api/[...path]/route.ts); vacia = backend local.
const COOKIE = "backend_url";

export function getBackendUrl(): string {
  if (typeof document === "undefined") return "";
  const m = document.cookie.match(new RegExp(`(?:^|; )${COOKIE}=([^;]*)`));
  return m ? decodeURIComponent(m[1]) : "";
}

export function normalizeBackendUrl(raw: string): string | null {
  const v = raw.trim();
  if (!v) return "";
  try {
    const u = new URL(/^https?:\/\//.test(v) ? v : `https://${v}`);
    return u.protocol === "http:" || u.protocol === "https:" ? u.origin : null;
  } catch {
    return null;
  }
}

export function setBackendUrl(url: string) {
  document.cookie = url
    ? `${COOKIE}=${encodeURIComponent(url)}; path=/; max-age=${60 * 60 * 24 * 30}; samesite=lax`
    : `${COOKIE}=; path=/; max-age=0`;
}
