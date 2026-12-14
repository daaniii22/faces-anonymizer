"use client";

import clsx from "clsx";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { api, GENERATIVE, MODEL_NAMES, type Detection, type Job, type Method, type Variant } from "@/api/client";
import { CompareSlider } from "@/components/CompareSlider";
import { Dropzone } from "@/components/Dropzone";
import { FaceList, FaceOverlay, Segmented, Switch, type FaceChoice } from "@/components/FacePicker";
import { Report } from "@/components/Report";
import { StatusPill, useHealth } from "@/components/StatusPill";

type Step = "upload" | "pick" | "result";

const MODELS: { value: Method; label: string }[] = [
  { value: "modelo1", label: "Modelo 1" },
  { value: "generativo", label: "Modelo 2" },
  { value: "comparar", label: "Comparar" },
];

const CLASSIC: { value: Method; label: string }[] = [
  { value: "emborronado", label: "Blur" },
  { value: "pixelado", label: "Pixelado" },
  { value: "emoji", label: "Emoji" },
];

const METHOD_HINT: Partial<Record<Method, string>> = {
  modelo1: "Blended Latent Diffusion: bucle DDIM propio que mezcla en cada paso la cara nueva con el fondo original.",
  generativo: "SD Inpainting con OpenPose, filtro ArcFace (regenera si se parece demasiado) y ajuste de color.",
  comparar: "Pasa las mismas caras por los dos modelos con la misma semilla y compara el resultado.",
};

const STEPS: { id: Step; label: string }[] = [
  { id: "upload", label: "Subir" },
  { id: "pick", label: "Elegir caras" },
  { id: "result", label: "Resultado" },
];

export default function Home() {
  const { health, offline, refresh } = useHealth();
  const [step, setStep] = useState<Step>("upload");
  const [detecting, setDetecting] = useState(false);
  const [detection, setDetection] = useState<Detection | null>(null);
  const [choices, setChoices] = useState<FaceChoice[]>([]);
  const [hovered, setHovered] = useState<number | null>(null);
  const [method, setMethod] = useState<Method>("generativo");
  const [seed, setSeed] = useState(0);
  const [label, setLabel] = useState(true);
  const [job, setJob] = useState<Job | null>(null);
  const poll = useRef<ReturnType<typeof setTimeout>>(undefined);

  const ready = !!health?.ready && !offline;
  const generative = GENERATIVE.includes(method);
  const selectedCount = choices.filter((c) => c.selected).length;
  const src = detection ? api.sessionImage(detection.session_id) : "";

  useEffect(() => () => clearTimeout(poll.current), []);

  async function onFile(file: File) {
    setDetecting(true);
    try {
      const d = await api.detect(file);
      if (!d.faces.length) {
        toast.error("No se ha detectado ninguna cara en esta foto");
        return;
      }
      setDetection(d);
      // Los posibles menores vienen marcados por defecto
      setChoices(d.faces.map((f) => ({ selected: f.likely_minor, age: f.age, sex: f.sex, extra: "" })));
      setJob(null);
      setStep("pick");
      const minors = d.faces.filter((f) => f.likely_minor).length;
      toast.success(
        `${d.faces.length} ${d.faces.length === 1 ? "cara detectada" : "caras detectadas"}` +
          (minors ? ` · ${minors} ${minors === 1 ? "posible menor marcado" : "posibles menores marcados"}` : ""),
      );
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setDetecting(false);
    }
  }

  async function run(seedValue = seed) {
    if (!detection) return;
    const faces = choices
      .map((c, index) => ({ c, index, f: detection.faces[index] }))
      .filter(({ c }) => c.selected)
      .map(({ c, index, f }) => ({
        index,
        // Solo se envia lo que el usuario ha cambiado: asi el filtro sabe si usar el estimador
        age: c.age !== f.age ? c.age : undefined,
        sex: c.sex !== f.sex ? c.sex : undefined,
        extra: c.extra.trim(),
      }));
    try {
      const j = await api.createJob({ session_id: detection.session_id, faces, method, seed: seedValue, label });
      setJob(j);
      setStep("result");
      watch(j.id);
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  function watch(id: string) {
    clearTimeout(poll.current);
    const tick = async () => {
      try {
        const j = await api.job(id);
        setJob(j);
        if (j.status === "error") toast.error(j.error ?? "La anonimización ha fallado");
        if (j.status === "done" || j.status === "error") return;
      } catch (e) {
        toast.error((e as Error).message);
        return;
      }
      poll.current = setTimeout(tick, 1000);
    };
    poll.current = setTimeout(tick, 500);
  }

  function reset() {
    clearTimeout(poll.current);
    setDetection(null);
    setChoices([]);
    setJob(null);
    setStep("upload");
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-8 px-5 py-8 sm:px-8">
        <header className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold">Anonimizador de caras</h1>
            <p className="text-sm text-muted">Sustituye solo las caras que elijas por caras de personas que no existen.</p>
          </div>
          <StatusPill
            health={health}
            offline={offline}
            onBackendChange={() => {
              // Las fotos subidas viven en el backend anterior
              reset();
              refresh();
            }}
          />
        </header>

        <Stepper step={step} />

        <AnimatePresence mode="popLayout" initial={false}>
          <motion.main
            key={step}
            initial={{ opacity: 0, transform: "translateY(8px)", filter: "blur(4px)" }}
            animate={{ opacity: 1, transform: "translateY(0px)", filter: "blur(0px)" }}
            exit={{ opacity: 0, filter: "blur(4px)", transition: { duration: 0.15, ease: [0.23, 1, 0.32, 1] } }}
            transition={{ duration: 0.25, ease: [0.23, 1, 0.32, 1] }}
            className="flex-1"
          >
            {step === "upload" && (
              <div className="mx-auto max-w-2xl space-y-4">
                <Dropzone onFile={onFile} busy={detecting} disabled={!ready} />
                {!ready && (
                  <p className="text-center text-sm text-muted">
                    {offline
                      ? "Arranca el backend local (uv run anon-api) o pulsa la pastilla de arriba y pega la URL de Colab."
                      : health?.error
                        ? health.error
                        : "Esperando a que el backend cargue los modelos…"}
                  </p>
                )}
              </div>
            )}

            {step === "pick" && detection && (
              <div className="grid gap-6 lg:grid-cols-[1fr_380px]">
                <div className="space-y-3">
                  <FaceOverlay
                    detection={detection}
                    src={src}
                    choices={choices}
                    onToggle={(i) => setChoices((cs) => cs.map((c, j) => (j === i ? { ...c, selected: !c.selected } : c)))}
                    hovered={hovered}
                    onHover={setHovered}
                  />
                  <p className="text-xs text-muted">
                    Pulsa sobre una cara para marcarla. Revisa la edad y el sexo de los menores: el estimador falla a menudo con niños.
                  </p>
                </div>

                <aside className="flex flex-col gap-5">
                  <section className="space-y-2">
                    <h2 className="text-sm font-semibold">
                      Caras <span className="text-muted tabular-nums">· {selectedCount} de {detection.faces.length} se ocultarán</span>
                    </h2>
                    <div className="max-h-[38vh] overflow-y-auto pr-1">
                      <FaceList
                        detection={detection}
                        src={src}
                        choices={choices}
                        onChange={(i, patch) => setChoices((cs) => cs.map((c, j) => (j === i ? { ...c, ...patch } : c)))}
                        hovered={hovered}
                        onHover={setHovered}
                        showAttributes={generative}
                      />
                    </div>
                  </section>

                  <section className="space-y-3">
                    <h2 className="text-sm font-semibold">Cómo ocultarlas</h2>
                    <div className="space-y-1.5">
                      <p className="text-[11px] font-medium text-muted">Caras sintéticas</p>
                      <Segmented value={method} onChange={setMethod} options={MODELS} />
                    </div>
                    <div className="space-y-1.5">
                      <p className="text-[11px] font-medium text-muted">Métodos clásicos</p>
                      <Segmented value={method} onChange={setMethod} options={CLASSIC} />
                    </div>
                    {METHOD_HINT[method] && <p className="text-xs text-muted">{METHOD_HINT[method]}</p>}
                    {(method === "modelo1" || method === "comparar") && health?.model1 === "sin cargar" && (
                      <p className="text-xs text-warning">La primera vez que uses el Modelo 1 tardará un poco más en cargarlo.</p>
                    )}
                    <div
                      className={clsx(
                        "flex items-center justify-between gap-3 transition-opacity duration-150",
                        !generative && "pointer-events-none opacity-40",
                      )}
                    >
                      <label className="flex items-center gap-2 text-sm">
                        Semilla
                        <input
                          type="number"
                          value={seed}
                          onChange={(e) => setSeed(Number.isNaN(e.target.valueAsNumber) ? 0 : Math.trunc(e.target.valueAsNumber))}
                          className="h-8 w-20 rounded-lg bg-surface px-2 text-sm tabular-nums shadow-[0_0_0_1px_var(--border)] outline-none focus:shadow-[0_0_0_2px_var(--accent)]"
                        />
                      </label>
                      <div className="flex items-center gap-2 text-sm">
                        Etiqueta «IA»
                        <Switch checked={label} onChange={setLabel} label="Añadir etiqueta visible de caras sintéticas" />
                      </div>
                    </div>
                  </section>

                  <div className="flex gap-2">
                    <button type="button" onClick={reset} className="pressable h-11 rounded-xl px-4 text-sm font-medium text-muted hover:bg-line hover:text-foreground">
                      Otra foto
                    </button>
                    <button
                      type="button"
                      disabled={!selectedCount || !ready}
                      onClick={() => run()}
                      className="pressable h-11 flex-1 rounded-xl bg-accent text-sm font-medium text-white shadow-sm disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {!selectedCount
                        ? "Marca al menos una cara"
                        : method === "comparar"
                          ? `Comparar en ${selectedCount} ${selectedCount === 1 ? "cara" : "caras"}`
                          : `Anonimizar ${selectedCount} ${selectedCount === 1 ? "cara" : "caras"}`}
                    </button>
                  </div>
                </aside>
              </div>
            )}

            {step === "result" && detection && job && (
              <ResultView
                key={job.id}
                detection={detection}
                job={job}
                src={src}
                onBack={() => setStep("pick")}
                onRetry={() => {
                  // Misma seleccion con la semilla siguiente: otra cara sintetica
                  setSeed(seed + 1);
                  run(seed + 1);
                }}
                onReset={reset}
              />
            )}
          </motion.main>
        </AnimatePresence>

        <footer className="text-xs text-muted">
          Imagen modificada con IA: las caras sustituidas pertenecen a personas que no existen. Si publicas la foto, indícalo (AI Act, art. 50).
        </footer>
      </div>
    </MotionConfig>
  );
}

function Stepper({ step }: { step: Step }) {
  const at = STEPS.findIndex((s) => s.id === step);
  return (
    <ol className="flex items-center gap-2 text-sm">
      {STEPS.map((s, i) => (
        <li key={s.id} className="flex items-center gap-2">
          <span
            className={clsx(
              "flex size-6 items-center justify-center rounded-full text-xs font-semibold tabular-nums transition-colors duration-200",
              i <= at ? "bg-accent text-white" : "bg-line text-muted",
            )}
          >
            {i + 1}
          </span>
          <span className={clsx("transition-colors duration-200", i === at ? "font-medium text-foreground" : "text-muted")}>{s.label}</span>
          {i < STEPS.length - 1 && <span className="mx-1 h-px w-6 bg-line sm:w-10" />}
        </li>
      ))}
    </ol>
  );
}

function ResultView({
  detection,
  job,
  src,
  onBack,
  onRetry,
  onReset,
}: {
  detection: Detection;
  job: Job;
  src: string;
  onBack: () => void;
  onRetry: () => void;
  onReset: () => void;
}) {
  const running = job.status === "queued" || job.status === "running";
  const progress = job.total ? job.done / job.total : 0;
  const comparing = job.method === "comparar";
  const generative = GENERATIVE.includes(job.method);
  const caption = useMemo(() => {
    if (job.status === "queued") return "En cola…";
    if (job.status === "running") {
      if (job.phase === "cargando_modelo1") return "Cargando el Modelo 1…";
      const who = comparing && job.phase ? `${MODEL_NAMES[job.phase]?.short} · ` : "";
      return job.current != null ? `${who}cara ${job.current + 1} · ${job.done} de ${job.total} listas` : "Preparando…";
    }
    if (job.status === "error") return "Algo ha fallado";
    const n = job.total / job.variants.length;
    const what = comparing ? `${n} ${n === 1 ? "cara comparada" : "caras comparadas"}` : `${n} ${n === 1 ? "cara anonimizada" : "caras anonimizadas"}`;
    return `${what} en ${job.elapsed.toFixed(1)} s`;
  }, [job, comparing]);

  // Pares que se pueden enfrentar en el deslizador
  const pairs = useMemo(() => {
    const name = (v: Variant) => MODEL_NAMES[v]?.short ?? "Anonimizada";
    const orig = { src, label: "Original" };
    const img = (v: Variant) => ({ src: api.jobImage(job.id, v), label: name(v) });
    if (!comparing) return [{ id: "single", tab: "", before: orig, after: img(job.variants[0]) }];
    return [
      { id: "m1m2", tab: "Modelo 1 ↔ Modelo 2", before: img("modelo1"), after: img("generativo") },
      { id: "o1", tab: "Original ↔ Modelo 1", before: orig, after: img("modelo1") },
      { id: "o2", tab: "Original ↔ Modelo 2", before: orig, after: img("generativo") },
    ];
  }, [comparing, job.id, job.variants, src]);
  const [pairId, setPairId] = useState(pairs[0].id);
  const pair = pairs.find((p) => p.id === pairId) ?? pairs[0];

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_380px]">
      <div className="space-y-3">
        {job.status === "done" && comparing && (
          <Segmented value={pair.id} onChange={setPairId} options={pairs.map((p) => ({ value: p.id, label: p.tab }))} />
        )}
        {job.status === "done" ? (
          <CompareSlider
            key={pair.id}
            before={pair.before.src}
            after={pair.after.src}
            beforeLabel={pair.before.label}
            afterLabel={pair.after.label}
            width={detection.width}
            height={detection.height}
          />
        ) : (
          <div className="card relative overflow-hidden p-0">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={src} alt="Foto original" width={detection.width} height={detection.height} className={clsx("block h-auto w-full transition-[filter,opacity] duration-300", running && "opacity-70 blur-[2px]")} />
          </div>
        )}
      </div>

      <aside className="flex flex-col gap-5">
        <section className="card space-y-3 p-4">
          <div className="flex items-center gap-2 text-sm font-medium">
            {running && <span className="spinner size-4 rounded-full border-2 border-accent border-t-transparent" />}
            <span className="tabular-nums">{caption}</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-line">
            <div
              className={clsx("h-full origin-left rounded-full transition-transform duration-500 ease-linear", job.status === "error" ? "bg-danger" : "bg-accent")}
              style={{ transform: `scaleX(${job.status === "done" ? 1 : Math.max(progress, 0.03)})` }}
            />
          </div>
          {job.status === "error" && <p className="text-xs text-danger">{job.error}</p>}
          {running && generative && (
            <p className="text-xs text-muted">
              Cada cara puede tardar desde unos segundos (GPU) hasta varios minutos (Mac).
              {comparing && " Primero el Modelo 1 y después el Modelo 2."}
            </p>
          )}
        </section>

        {job.report.length > 0 && (
          <section className="space-y-2">
            <h2 className="text-sm font-semibold">Informe</h2>
            <Report job={job} />
          </section>
        )}

        {job.status === "done" && (
          <div className="flex gap-2">
            {job.variants.map((v) => (
              <a
                key={v}
                href={api.jobImage(job.id, v, true)}
                download
                className="pressable flex h-11 flex-1 items-center justify-center rounded-xl bg-accent text-sm font-medium text-white shadow-sm"
              >
                {comparing ? `Descargar ${MODEL_NAMES[v].short}` : "Descargar PNG"}
              </a>
            ))}
          </div>
        )}
        <div className="-mt-3 flex flex-wrap gap-2">
          <button type="button" disabled={running} onClick={onBack} className="pressable h-11 rounded-xl px-4 text-sm font-medium text-muted hover:bg-line hover:text-foreground disabled:opacity-40">
            Volver
          </button>
          {generative && (
            <button type="button" disabled={running} onClick={onRetry} className="pressable h-11 rounded-xl px-4 text-sm font-medium text-muted hover:bg-line hover:text-foreground disabled:opacity-40">
              Otra semilla
            </button>
          )}
          <button type="button" disabled={running} onClick={onReset} className="pressable h-11 rounded-xl px-4 text-sm font-medium text-muted hover:bg-line hover:text-foreground disabled:opacity-40">
            Otra foto
          </button>
        </div>
        <p className="text-xs text-muted">El PNG lleva metadatos IPTC que indican que la imagen se ha modificado con IA.</p>
      </aside>
    </div>
  );
}
