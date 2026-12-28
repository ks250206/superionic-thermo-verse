import { logSigma, methodName } from "../lib/format";
import { isExperiment, type Proposal } from "../lib/types";
import { Formula, Swatch } from "./ui";

interface Props {
  proposals: Proposal[];
  truth: boolean;
  selected: number | null;
  onSelect: (experiment: number) => void;
}

export function ExperimentTable({ proposals, truth, selected, onSelect }: Props) {
  return (
    <div className="overflow-x-auto">
      <table className="num w-full min-w-[640px] text-left">
        <thead className="text-xs text-muted">
          <tr className="[&>th]:py-2 [&>th]:pr-4 [&>th]:font-normal">
            <th>#</th>
            <th>組成</th>
            <th>方法</th>
            <th className="text-right">T (K)</th>
            <th className="text-right">観測 log σ</th>
            {truth && <th className="text-right">真値</th>}
            <th className="w-1/2">提案の理由</th>
          </tr>
        </thead>
        <tbody>
          {proposals.map((p) =>
            isExperiment(p) ? (
              <tr
                key={p.seq}
                aria-selected={p.experiment === selected}
                className={`cursor-pointer border-t border-line align-top [&>td]:py-1.5 [&>td]:pr-4 ${
                  p.experiment === selected ? "bg-surface" : "hover:bg-surface"
                }`}
                onClick={() => onSelect(p.experiment)}
              >
                <td>
                  <button
                    className="underline-offset-4 hover:underline"
                    aria-label={`実験 ${p.experiment} を選ぶ`}
                  >
                    {p.experiment}
                  </button>
                </td>
                <td>
                  <Formula>{p.formula}</Formula>
                </td>
                <td className="whitespace-nowrap">{methodName(p.method)}</td>
                <td className="text-right">{p.temperature}</td>
                <td className="text-right whitespace-nowrap">
                  {p.status === "failed" ? (
                    <span className="text-muted">合成失敗</span>
                  ) : (
                    <span className="inline-flex items-center gap-2">
                      <Swatch value={p.observed.log_sigma} />
                      {logSigma(p.observed.log_sigma)}
                    </span>
                  )}
                </td>
                {truth && <td className="text-right">{logSigma(p.truth?.log_sigma)}</td>}
                <td className="text-muted">{p.reason}</td>
              </tr>
            ) : (
              <tr
                key={p.seq}
                className="border-t border-line align-top text-muted [&>td]:py-1.5 [&>td]:pr-4"
              >
                <td>–</td>
                <td className="break-all">{p.formula}</td>
                <td className="whitespace-nowrap">{methodName(p.method)}</td>
                <td className="text-right">{p.temperature ?? "–"}</td>
                <td colSpan={truth ? 3 : 2}>受付不可: {p.observed.rejected}</td>
              </tr>
            ),
          )}
        </tbody>
      </table>
    </div>
  );
}
