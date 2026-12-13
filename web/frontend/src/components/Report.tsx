import clsx from "clsx";
import { describe, type Job } from "@/api/client";

const THRESHOLD = 0.3;

export function Report({ job }: { job: Job }) {
  if (job.method !== "generativo") {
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
                  {r.similitud == null ? "—" : r.similitud.toFixed(2)}
                </td>
                <td className="text-right">{r.segundos != null ? `${r.segundos.toFixed(1)} s` : "—"}</td>
                <td className="text-right">
                  <span
                    className={clsx(
                      "rounded-full px-2 py-0.5 text-xs font-medium",
                      r.anonima ? "bg-success/15 text-success" : "bg-warning/15 text-warning",
                    )}
                  >
                    {r.anonima ? "Anónima" : "Revisar"}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="max-w-[65ch] text-xs text-muted">
        Similitud ArcFace entre la cara original y la nueva. Por debajo de {THRESHOLD.toFixed(2).replace(".", ",")} se
        considera otra persona. Si una cara sale como «Revisar», prueba con otra semilla.
      </p>
    </div>
  );
}
