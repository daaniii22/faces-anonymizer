"use client";

import clsx from "clsx";
import { describe, type Detection, type Sex } from "@/api/client";

export interface FaceChoice {
  selected: boolean;
  age: number;
  sex: Sex;
  extra: string;
}

// Foto con las caras numeradas y clicables
export function FaceOverlay({
  detection,
  src,
  choices,
  onToggle,
  hovered,
  onHover,
}: {
  detection: Detection;
  src: string;
  choices: FaceChoice[];
  onToggle: (i: number) => void;
  hovered: number | null;
  onHover: (i: number | null) => void;
}) {
  const { width: W, height: H } = detection;
  return (
    <div className="card relative overflow-hidden p-0">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt="Foto subida" width={W} height={H} className="block h-auto w-full select-none" draggable={false} />
      {detection.faces.map((f, i) => {
        const [x0, y0, x1, y1] = f.bbox;
        const on = choices[i]?.selected;
        return (
          <button
            key={f.index}
            type="button"
            aria-pressed={on}
            aria-label={`Cara ${i + 1}: ${on ? "se ocultará" : "se mantiene"}`}
            onClick={() => onToggle(i)}
            onPointerEnter={() => onHover(i)}
            onPointerLeave={() => onHover(null)}
            style={{
              left: `${(x0 / W) * 100}%`,
              top: `${(y0 / H) * 100}%`,
              width: `${((x1 - x0) / W) * 100}%`,
              height: `${((y1 - y0) / H) * 100}%`,
            }}
            className={clsx(
              "pressable absolute rounded-lg",
              on
                ? "bg-accent/15 shadow-[0_0_0_2px_var(--accent)]"
                : "shadow-[0_0_0_2px_rgb(255_255_255/0.85)]",
              hovered === i && !on && "bg-white/15",
            )}
          >
            <span
              className={clsx(
                "absolute -top-2.5 -left-2.5 flex size-6 items-center justify-center rounded-full text-xs font-semibold tabular-nums shadow-sm",
                "transition-colors duration-150",
                on ? "bg-accent text-white" : "bg-white text-stone-900",
              )}
            >
              {i + 1}
            </span>
          </button>
        );
      })}
    </div>
  );
}

// Miniatura de la cara recortada con CSS a partir de la foto completa
function Thumb({ detection, src, i }: { detection: Detection; src: string; i: number }) {
  const T = 44;
  const [x0, y0, x1, y1] = detection.faces[i].bbox;
  const side = Math.max(x1 - x0, y1 - y0) * 1.35;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  const k = T / side;
  return (
    <div
      aria-hidden
      className="shrink-0 rounded-xl bg-line"
      style={{
        width: T,
        height: T,
        backgroundImage: `url(${src})`,
        backgroundSize: `${detection.width * k}px ${detection.height * k}px`,
        backgroundPosition: `${-(cx - side / 2) * k}px ${-(cy - side / 2) * k}px`,
      }}
    />
  );
}

export function FaceList({
  detection,
  src,
  choices,
  onChange,
  hovered,
  onHover,
  showAttributes,
}: {
  detection: Detection;
  src: string;
  choices: FaceChoice[];
  onChange: (i: number, patch: Partial<FaceChoice>) => void;
  hovered: number | null;
  onHover: (i: number | null) => void;
  showAttributes: boolean;
}) {
  return (
    <ul className="flex flex-col gap-2">
      {detection.faces.map((f, i) => {
        const c = choices[i];
        return (
          <li
            key={f.index}
            onPointerEnter={() => onHover(i)}
            onPointerLeave={() => onHover(null)}
            className={clsx(
              "rounded-xl p-3 transition-[background-color,box-shadow] duration-150",
              c.selected ? "bg-accent-soft shadow-[0_0_0_1px_var(--accent)]" : "bg-surface shadow-[0_0_0_1px_var(--border)]",
              hovered === i && !c.selected && "bg-line",
            )}
          >
            <div className="flex items-center gap-3">
              <Thumb detection={detection} src={src} i={i} />
              <div className="min-w-0 flex-1">
                <p className="flex items-center gap-2 text-sm font-medium">
                  <span className="tabular-nums">Cara {i + 1}</span>
                  {f.likely_minor && (
                    <span className="rounded-full bg-warning/15 px-2 py-0.5 text-[11px] font-medium text-warning">
                      Posible menor
                    </span>
                  )}
                </p>
                <p className="truncate text-xs text-muted">Estimado: {describe(f.age, f.sex)}</p>
              </div>
              <Switch checked={c.selected} onChange={(v) => onChange(i, { selected: v })} label={`Ocultar cara ${i + 1}`} />
            </div>

            {/* Correcciones: solo importan si la cara se va a sustituir por una sintetica */}
            <div
              className={clsx(
                "grid transition-[grid-template-rows,opacity] duration-200 ease-(--ease-out)",
                c.selected && showAttributes ? "grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0",
              )}
            >
              <div className="overflow-hidden" inert={!(c.selected && showAttributes)}>
                <div className="grid grid-cols-[80px_1fr] gap-2 pt-3">
                  <label className="flex flex-col gap-1 text-[11px] font-medium text-muted">
                    Edad
                    <input
                      type="number"
                      min={1}
                      max={100}
                      value={c.age}
                      onChange={(e) => onChange(i, { age: clampAge(e.target.valueAsNumber) })}
                      className="h-9 rounded-lg bg-background px-2 text-sm text-foreground tabular-nums shadow-[0_0_0_1px_var(--border)] outline-none focus:shadow-[0_0_0_2px_var(--accent)]"
                    />
                  </label>
                  <div className="flex flex-col gap-1 text-[11px] font-medium text-muted">
                    Sexo
                    <Segmented
                      value={c.sex}
                      onChange={(v) => onChange(i, { sex: v })}
                      options={[
                        { value: "F", label: "Mujer" },
                        { value: "M", label: "Hombre" },
                      ]}
                    />
                  </div>
                  <label className="col-span-2 flex flex-col gap-1 text-[11px] font-medium text-muted">
                    Rasgos extra (opcional, en inglés)
                    <input
                      type="text"
                      maxLength={200}
                      placeholder="curly hair, freckles…"
                      value={c.extra}
                      onChange={(e) => onChange(i, { extra: e.target.value })}
                      className="h-9 rounded-lg bg-background px-2 text-sm text-foreground shadow-[0_0_0_1px_var(--border)] outline-none placeholder:text-muted/60 focus:shadow-[0_0_0_2px_var(--accent)]"
                    />
                  </label>
                </div>
              </div>
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function clampAge(v: number) {
  if (Number.isNaN(v)) return 1;
  return Math.max(1, Math.min(100, Math.round(v)));
}

export function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={clsx(
        "pressable relative h-6 w-10 shrink-0 rounded-full",
        checked ? "bg-accent" : "bg-stone-300 dark:bg-stone-700",
      )}
    >
      <span
        className="absolute top-0.5 left-0.5 size-5 rounded-full bg-white shadow-sm transition-transform duration-200 ease-(--ease-out)"
        style={{ transform: checked ? "translateX(16px)" : "translateX(0)" }}
      />
    </button>
  );
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
}) {
  return (
    <div className="flex h-9 rounded-lg bg-background p-0.5 shadow-[0_0_0_1px_var(--border)]">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={value === o.value}
          onClick={() => onChange(o.value)}
          className={clsx(
            "pressable flex-1 rounded-md px-2 text-sm font-medium whitespace-nowrap",
            value === o.value ? "bg-surface text-foreground shadow-sm" : "text-muted hover:text-foreground",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
