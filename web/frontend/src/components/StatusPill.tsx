"use client";

import clsx from "clsx";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { api, getBackendUrl, normalizeBackendUrl, setBackendUrl, type Health } from "@/api/client";

// Estado del backend: cargando modelos, listo o caido
export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      try {
        const h = await api.health();
        if (!alive) return;
        setHealth(h);
        setOffline(false);
        timer = setTimeout(tick, h.ready ? 15000 : 2000);
      } catch {
        if (!alive) return;
        setOffline(true);
        timer = setTimeout(tick, 3000);
      }
    };
    tick();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [version]);

  // Vuelve a preguntar en cuanto cambia la URL del backend
  const refresh = useCallback(() => {
    setHealth(null);
    setOffline(false);
    setVersion((v) => v + 1);
  }, []);

  return { health, offline, refresh };
}

export function StatusPill({
  health,
  offline,
  onBackendChange,
}: {
  health: Health | null;
  offline: boolean;
  onBackendChange: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [remote, setRemote] = useState("");
  const [draft, setDraft] = useState("");
  const panel = useRef<HTMLDivElement>(null);

  // La cookie solo existe en el navegador: se lee tras hidratar para no desajustar el HTML
  useEffect(() => {
    const url = getBackendUrl();
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setRemote(url);
    setDraft(url);
  }, []);

  // Cierra al hacer clic fuera o con Escape
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (panel.current && !panel.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  function apply(url: string) {
    setBackendUrl(url);
    setRemote(url);
    setDraft(url);
    setOpen(false);
    onBackendChange();
    toast.success(url ? "Conectando al backend remoto…" : "Usando el backend local");
  }

  function save() {
    const url = normalizeBackendUrl(draft);
    if (url === null) {
      toast.error("La URL no es válida");
      return;
    }
    apply(url);
  }

  let tone: "ok" | "wait" | "bad" = "wait";
  let text = "Conectando…";
  if (offline) {
    tone = "bad";
    text = "Backend apagado";
  } else if (health?.error) {
    tone = "bad";
    text = "Error al cargar modelos";
  } else if (health?.ready) {
    tone = "ok";
    text = health.dummy ? "Modo prueba" : `Listo · ${health.device?.toUpperCase()}`;
  } else if (health) {
    text = "Cargando modelos…";
  }
  const where = remote ? new URL(remote).hostname : "local";

  return (
    <div ref={panel} className="relative">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        title={health?.error ?? "Cambiar el backend"}
        className="pressable flex items-center gap-2 rounded-full bg-surface px-3 py-1.5 text-xs font-medium text-muted shadow-[0_0_0_1px_var(--border)] hover:text-foreground"
      >
        <span
          className={clsx(
            "size-2 rounded-full",
            tone === "ok" && "bg-success",
            tone === "wait" && "animate-pulse bg-warning",
            tone === "bad" && "bg-danger",
          )}
        />
        {text}
        <span className="max-w-32 truncate text-muted/70">· {where}</span>
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, transform: "scale(0.96) translateY(-4px)" }}
            animate={{ opacity: 1, transform: "scale(1) translateY(0px)" }}
            exit={{ opacity: 0, transform: "scale(0.98)", transition: { duration: 0.12 } }}
            transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
            style={{ transformOrigin: "top right" }}
            className="card absolute top-full right-0 z-20 mt-2 w-80 space-y-3 p-4"
          >
            <div>
              <p className="text-sm font-semibold">Backend</p>
              <p className="text-xs text-muted">
                Pega la URL que imprime el notebook de Colab (ngrok o Cloudflare). Déjala vacía para usar el backend local.
              </p>
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                save();
              }}
              className="space-y-2"
            >
              <input
                type="url"
                inputMode="url"
                autoFocus
                spellCheck={false}
                placeholder="https://xxxx.ngrok-free.dev"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                className="h-9 w-full rounded-lg bg-background px-2 text-sm shadow-[0_0_0_1px_var(--border)] outline-none placeholder:text-muted/60 focus:shadow-[0_0_0_2px_var(--accent)]"
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!remote}
                  onClick={() => apply("")}
                  className="pressable h-9 rounded-lg px-3 text-sm font-medium text-muted hover:bg-line hover:text-foreground disabled:opacity-40"
                >
                  Usar local
                </button>
                <button type="submit" className="pressable h-9 flex-1 rounded-lg bg-accent text-sm font-medium text-white">
                  Conectar
                </button>
              </div>
            </form>
            {health && !offline && (
              <p className="text-[11px] text-muted">
                {health.device?.toUpperCase()} · {health.steps} pasos · Modelo 1: {health.model1}
              </p>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
