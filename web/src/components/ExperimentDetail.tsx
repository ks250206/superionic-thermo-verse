import { describePhase, logSigma, methodName, observedName } from "../lib/format";
import type { Experiment } from "../lib/types";
import { Formula, Name, Swatch } from "./ui";

export function ExperimentDetail({ e, truth }: { e: Experiment; truth: boolean }) {
  return (
    <div className="num">
      <div className="flex flex-wrap items-baseline gap-x-3">
        <span className="text-lg font-semibold">
          <Formula>{e.formula}</Formula>
        </span>
        <span>
          {methodName(e.method)}、{e.temperature} K
        </span>
        <span className="text-muted">実験 {e.experiment}</span>
      </div>
      {e.reason && (
        <p className="mt-2 max-w-[70ch] border-l-2 border-line-strong pl-3">{e.reason}</p>
      )}
      <dl className="mt-3 flex flex-wrap gap-x-8 gap-y-2">
        <div>
          <dt className="text-xs text-muted">観測した log σ（300 K）</dt>
          <dd className="font-medium">
            {e.status === "failed" ? "合成失敗" : logSigma(e.observed.log_sigma)}
          </dd>
        </div>
        {truth && e.truth && (
          <div>
            <dt className="text-xs text-muted">真の log σ</dt>
            <dd className="font-medium">{logSigma(e.truth.log_sigma)}</dd>
          </div>
        )}
      </dl>
      {e.observed.phases && (
        <div className="mt-3">
          <div className="text-xs text-muted">観測した生成相（unknown は未同定の相）</div>
          <ul className="flex flex-wrap gap-x-5">
            {e.observed.phases.map((p) => (
              <li key={p.name}>
                <Name value={observedName(p.name)} /> {p.percent}%
              </li>
            ))}
          </ul>
        </div>
      )}
      {truth && e.truth && (
        <table className="mt-3 w-full max-w-[560px] text-left">
          <thead className="text-xs text-muted">
            <tr className="[&>th]:font-normal">
              <th>真の生成相</th>
              <th>種類</th>
              <th className="text-right">割合</th>
              <th className="text-right">log σ</th>
            </tr>
          </thead>
          <tbody>
            {e.truth.phases.map((p) => {
              const d = describePhase(p.id);
              return (
                <tr key={p.id} className="border-t border-line [&>td]:py-1">
                  <td>
                    <Formula>{d.formula}</Formula>
                  </td>
                  <td className="text-muted">{d.kind}</td>
                  <td className="text-right">{(100 * p.atomic).toFixed(1)}%</td>
                  <td className="text-right">
                    <span className="inline-flex items-center gap-2">
                      <Swatch value={p.log_sigma} />
                      {logSigma(p.log_sigma)}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}
