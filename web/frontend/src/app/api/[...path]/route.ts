import type { NextRequest } from "next/server";

// Proxy de /api/* al backend FastAPI. La URL se elige en la interfaz (cookie "backend_url"),
// p. ej. la de ngrok de Colab; si no hay, se usa BACKEND_URL o el backend local.
// Al pasar por aqui el navegador no ve CORS ni la pagina de aviso de ngrok.
const DEFAULT_BACKEND = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
const FORWARD = ["content-type", "content-disposition", "cache-control"];

function backendUrl(req: NextRequest) {
  const raw = req.cookies.get("backend_url")?.value;
  if (raw) {
    try {
      const u = new URL(decodeURIComponent(raw));
      if (u.protocol === "http:" || u.protocol === "https:") return u.origin;
    } catch {}
  }
  return DEFAULT_BACKEND.replace(/\/+$/, "");
}

async function proxy(req: NextRequest) {
  const target = `${backendUrl(req)}${req.nextUrl.pathname}${req.nextUrl.search}`;
  const headers = new Headers({ "ngrok-skip-browser-warning": "1" });
  const ct = req.headers.get("content-type");
  if (ct) headers.set("content-type", ct);
  const hasBody = req.method !== "GET" && req.method !== "HEAD";
  try {
    const res = await fetch(target, {
      method: req.method,
      headers,
      body: hasBody ? await req.arrayBuffer() : undefined,
      cache: "no-store",
      signal: AbortSignal.timeout(120_000),
    });
    const out = new Headers();
    for (const h of FORWARD) {
      const v = res.headers.get(h);
      if (v) out.set(h, v);
    }
    return new Response(res.body, { status: res.status, headers: out });
  } catch {
    return Response.json({ detail: `No se puede contactar con el backend (${backendUrl(req)})` }, { status: 502 });
  }
}

export const GET = proxy;
export const POST = proxy;
