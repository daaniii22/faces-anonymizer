"use client";

import clsx from "clsx";
import { useEffect, useState } from "react";
import { api, type Health } from "@/api/client";

// Estado del backend: cargando modelos, listo o caido
export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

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
  }, []);

  return { health, offline };
}

export function StatusPill({ health, offline }: { health: Health | null; offline: boolean }) {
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

  return (
    <div
      title={health?.error ?? health?.inpaint_model ?? undefined}
      className="flex items-center gap-2 rounded-full bg-surface px-3 py-1.5 text-xs font-medium text-muted shadow-[0_0_0_1px_var(--border)]"
    >
      <span
        className={clsx(
          "size-2 rounded-full",
          tone === "ok" && "bg-success",
          tone === "wait" && "bg-warning animate-pulse",
          tone === "bad" && "bg-danger",
        )}
      />
      {text}
    </div>
  );
}
