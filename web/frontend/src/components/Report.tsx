import clsx from "clsx";
import { describe, finalSim, isAnonymous, MODEL_NAMES, THRESHOLD, type Job, type ReportRow } from "@/api/client";

const fmt = (v: number | null | undefined, d = 2) => (v == null ? "—" : v.toFixed(d));
const threshold = THRESHOLD.toFixed(2).replace(".", ",");

function Badge({ ok }: { ok: boolean }) {
  return (
    <span
      className={clsx(
        "rounded-full px-2 py-0.5 text-xs font-medium",
        ok ? "bg-success/15 text-success" : "bg-warning/15 text-warning",
      )}
    >
      {ok ? "Anónima" : "Revisar"}
    </span>
  );
}

export function Report({ job }: { job: Job }) {
  if (job.method === "comparar") return <CompareReport job={job} />;
  if (job.method !== "generativo" && job.method !== "modelo1") {
    return (
      <p className="text-sm text-muted">
        {job.report.length} {job.report.length === 1 ? "cara ocultada" : "caras ocultadas"} con{" "}
        <span className="font-medium text-foreground">{job.method}</span>.
      </p>
    );
  }
  return (
    <div className="space-y-3">
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="text-xs text-muted">
            <tr className="whitespace-nowrap [&>th]:pb-2 [&>th]:font-medium [&>th+th]:pl-3">
              <th>Cara</th>
              <th>Pedida al modelo</th>
              <th className="text-right">Similitud</th>
              <th className="text-right">Tiempo</th>
              <th className="text-right">Estado</th>
            </tr>
          </thead>
          <tbody className="tabular-nums">
            {job.report.map((r) => (
              <tr key={r.cara} className="border-t border-line [&>td]:py-2 [&>td+td]:pl-3">
                <td className="font-medium">{r.cara}</td>
                <td className="whitespace-nowrap">
                  {r.edad_pedida != null && r.sexo_pedido ? describe(r.edad_pedida, r.sexo_pedido) : "—"}
                  {r.corregida && <span className="ml-1 text-xs text-muted">(corregida)</span>}
                </td>
                <td className="text-right" title={r.candidatas ? `${r.candidatas} candidatas generadas` : undefined}>
                  {fmt(finalSim(r))}
                </td>
                <td className="text-right">{r.segundos != null ? `${r.segundos.toFixed(1)} s` : "—"}</td>
                <td className="text-right">
                  <Badge ok={isAnonymous(r)} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="max-w-[65ch] text-xs text-muted">
        Similitud ArcFace entre la cara original y la de la foto final. Por debajo de {threshold} se considera otra
        persona. Si una cara sale como «Revisar», prueba con otra semilla.
      </p>
    </div>
  );
}

function summary(rows: ReportRow[]) {
  const sims = rows.map(finalSim).filter((v): v is number => v != null);
  const secs = rows.map((r) => r.segundos).filter((v): v is number => v != null);
  const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  return {
    anon: rows.filter(isAnonymous).length,
    n: rows.length,
    sim: mean(sims),
    secs: mean(secs),
  };
}

// Tabla de los dos modelos sobre las mismas caras, con la misma medida y la misma semilla
function CompareReport({ job }: { job: Job }) {
  const m1 = job.report.filter((r) => r.modelo === "modelo1");
  const m2 = job.report.filter((r) => r.modelo === "generativo");
  const faces = [...new Set(job.report.map((r) => r.cara))].sort((a, b) => a - b);
  const s1 = summary(m1);
  const s2 = summary(m2);
  // Menor similitud = mas anonimo; menor tiempo = mas rapido
  const better = (a: number | null, b: number | null) => (a == null || b == null || a === b ? null : a < b ? 1 : 2);

  const head = "whitespace-nowrap [&>th]:pb-2 [&>th]:font-medium [&>th+th]:pl-3";
  const win = "font-semibold text-foreground";

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2">
        {[
          { key: "modelo1", s: s1 },
          { key: "generativo", s: s2 },
        ].map(({ key, s }) => (
          <div key={key} className="rounded-xl bg-surface p-3 shadow-[0_0_0_1px_var(--border)]">
            <p className="text-sm font-semibold">{MODEL_NAMES[key].short}</p>
            <p className="truncate text-[11px] text-muted">{MODEL_NAMES[key].long}</p>
            <dl className="mt-2 grid grid-cols-[1fr_auto] gap-y-0.5 text-xs tabular-nums">
              <dt className="text-muted">Anónimas</dt>
              <dd className="text-right font-medium">
                {s.anon} / {s.n}
              </dd>
              <dt className="text-muted">Similitud media</dt>
              <dd className="text-right font-medium">{fmt(s.sim)}</dd>
              <dt className="text-muted">Tiempo / cara</dt>
              <dd className="text-right font-medium">{s.secs == null ? "—" : `${s.secs.toFixed(1)} s`}</dd>
            </dl>
          </div>
        ))}
      </div>

      {faces.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-muted">
              <tr className={head}>
                <th>Cara</th>
                <th className="text-right">Similitud M1</th>
                <th className="text-right">Similitud M2</th>
                <th className="text-right">Tiempo M1</th>
                <th className="text-right">Tiempo M2</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {faces.map((c) => {
                const a = m1.find((r) => r.cara === c);
                const b = m2.find((r) => r.cara === c);
                const sa = a ? finalSim(a) : null;
                const sb = b ? finalSim(b) : null;
                const ws = better(sa, sb);
                const wt = better(a?.segundos ?? null, b?.segundos ?? null);
                return (
                  <tr key={c} className="border-t border-line text-muted [&>td]:py-2 [&>td+td]:pl-3">
                    <td className="font-medium text-foreground">{c}</td>
                    <td className={clsx("text-right", ws === 1 && win, sa != null && sa >= THRESHOLD && "text-warning")}>
                      {fmt(sa)}
                    </td>
                    <td className={clsx("text-right", ws === 2 && win, sb != null && sb >= THRESHOLD && "text-warning")}>
                      {fmt(sb)}
                    </td>
                    <td className={clsx("text-right", wt === 1 && win)}>{a?.segundos != null ? `${a.segundos.toFixed(1)} s` : "…"}</td>
                    <td className={clsx("text-right", wt === 2 && win)}>{b?.segundos != null ? `${b.segundos.toFixed(1)} s` : "…"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <p className="max-w-[65ch] text-xs text-muted">
        Los dos modelos reciben las mismas caras, la misma semilla y los mismos pasos. La similitud ArcFace se mide igual
        en ambos, sobre la foto final; en negrita el mejor valor y en naranja lo que no baja de {threshold}. El Modelo 2
        regenera la cara si no pasa el filtro, por eso puede tardar más.
      </p>
    </div>
  );
}
