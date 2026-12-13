"use client";

import clsx from "clsx";
import { useRef, useState } from "react";

const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

export function Dropzone({
  onFile,
  busy,
  disabled,
}: {
  onFile: (file: File) => void;
  busy: boolean;
  disabled: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  const pick = (files: FileList | null) => {
    const f = files?.[0];
    if (f && ACCEPT.includes(f.type)) onFile(f);
  };

  return (
    <button
      type="button"
      disabled={disabled || busy}
      onClick={() => input.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        if (!disabled && !busy) pick(e.dataTransfer.files);
      }}
      className={clsx(
        "pressable card group flex w-full flex-col items-center justify-center gap-4 px-6 py-20 text-center",
        "disabled:cursor-not-allowed disabled:opacity-60",
        over && "shadow-[0_0_0_2px_var(--accent)]! bg-accent-soft",
      )}
    >
      <div
        className={clsx(
          "flex size-14 items-center justify-center rounded-2xl bg-accent-soft text-accent",
          "transition-transform duration-200 ease-(--ease-out)",
          over && "scale-110",
        )}
      >
        {busy ? (
          <span className="spinner size-6 rounded-full border-2 border-current border-t-transparent" />
        ) : (
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d="M12 16V4m0 0-4 4m4-4 4 4" />
            <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
          </svg>
        )}
      </div>
      <div className="space-y-1">
        <p className="text-base font-medium">{busy ? "Buscando caras…" : "Arrastra una foto o haz clic para elegirla"}</p>
        <p className="text-sm text-muted">JPG, PNG o WebP. Las fotos de grupo funcionan mejor.</p>
      </div>
      <input
        ref={input}
        type="file"
        accept={ACCEPT.join(",")}
        className="hidden"
        onChange={(e) => {
          pick(e.target.files);
          e.target.value = "";
        }}
      />
    </button>
  );
}
