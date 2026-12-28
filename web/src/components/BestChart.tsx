import { useState } from "react";
import { logSigma } from "../lib/format";
import { runningBest, ticks } from "../lib/geometry";
import type { Experiment } from "../lib/types";
import { Formula, useWidth } from "./ui";

const HEIGHT = 260;
const M = { top: 12, right: 12, bottom: 30, left: 34 };

interface Props {
  experiments: Experiment[];
  budget: number;
  truth: boolean;
  selected: number | null;
  onSelect: (experiment: number) => void;
}

export function BestChart({ experiments, budget, truth, selected, onSelect }: Props) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState<number | null>(null);
  const seen = experiments.map((e) => e.observed.log_sigma ?? null);
  const real = experiments.map((e) => (e.status === "ok" ? (e.truth?.log_sigma ?? null) : null));
  const best = runningBest(seen);
  const realBest = runningBest(real);

  const shown = [...seen, ...(truth ? real : [])].filter((v) => v !== null);
  const lo = Math.floor(Math.min(-6, ...shown) - 0.3);
  const hi = Math.ceil(Math.max(-3, ...shown) + 0.1);
  const inner = Math.max(0, width - M.left - M.right);
  const slot = inner / Math.max(1, budget);
  const x = (n: number) => M.left + slot * (n - 0.5);
  const y = (v: number) => M.top + ((hi - v) / (hi - lo)) * (HEIGHT - M.top - M.bottom);
  const floor = HEIGHT - M.bottom;

  const steps = (values: (number | null)[]) => {
    let d = "";
    values.forEach((v, i) => {
      if (v === null) return;
      d += d ? `H${x(i + 1)}V${y(v)}` : `M${x(i + 1)},${y(v)}`;
    });
    return d;
  };

  const active = hover === null ? undefined : experiments[hover - 1];
  const pick = (clientX: number, box: DOMRect) => {
    const n = Math.ceil((clientX - box.left - M.left) / slot);
    return n >= 1 && n <= experiments.length ? n : null;
  };

  return (
    <div>
      <div className="mb-1 flex flex-wrap gap-x-4 text-xs text-muted">
        <Key color="var(--muted)" dot>
          各実験の観測値
        </Key>
        <Key color="var(--series-1)">最良の観測値</Key>
        {truth && <Key color="var(--series-2)">最良の真値</Key>}
        <span>× は合成の失敗、▽ は検出限界以下</span>
      </div>
      <div ref={ref} className="relative">
        <svg
          width={width}
          height={HEIGHT}
          role="img"
          aria-label="実験ごとの log σ と最良値の推移。値は下の実験の表にあります。"
          className="cursor-pointer"
          onPointerMove={(e) => setHover(pick(e.clientX, e.currentTarget.getBoundingClientRect()))}
          onPointerLeave={() => setHover(null)}
          onClick={(e) => {
            const n = pick(e.clientX, e.currentTarget.getBoundingClientRect());
            if (n) onSelect(n);
          }}
        >
          {ticks(lo, hi, 7).map((v) => (
            <g key={v}>
              <line x1={M.left} x2={width - M.right} y1={y(v)} y2={y(v)} stroke="var(--border)" />
              <text x={M.left - 8} y={y(v) + 4} textAnchor="end">
                {String(v).replace("-", "−")}
              </text>
            </g>
          ))}
          {ticks(1, budget, Math.max(2, Math.floor(inner / 60))).map((n) => (
            <text key={n} x={x(n)} y={floor + 18} textAnchor="middle">
              {n}
            </text>
          ))}
          {[selected, hover].map(
            (n, i) =>
              n !== null && (
                <line
                  key={i}
                  x1={x(n)}
                  x2={x(n)}
                  y1={M.top}
                  y2={floor}
                  stroke={i ? "var(--border-strong)" : "var(--fg)"}
                />
              ),
          )}
          {truth && (
            <path d={steps(realBest)} fill="none" stroke="var(--series-2)" strokeWidth={2} />
          )}
          <path d={steps(best)} fill="none" stroke="var(--series-1)" strokeWidth={2} />
          {experiments.map((e, i) => {
            const v = seen[i] ?? null;
            const cx = x(e.experiment);
            if (v !== null)
              return (
                <circle
                  key={e.experiment}
                  cx={cx}
                  cy={y(v)}
                  r={Math.min(4, Math.max(2, slot / 2.2))}
                  fill="var(--muted)"
                  stroke="var(--bg)"
                  strokeWidth={slot > 8 ? 1.5 : 0}
                />
              );
            return (
              <text key={e.experiment} x={cx} y={floor - 5} textAnchor="middle">
                {e.status === "failed" ? "×" : "▽"}
              </text>
            );
          })}
        </svg>
        {active && (
          <div
            className="tip num"
            style={
              x(active.experiment) < width / 2
                ? { left: x(active.experiment) + 10, top: 8 }
                : { right: width - x(active.experiment) + 10, top: 8 }
            }
          >
            <div className="font-medium">
              {active.experiment}. <Formula>{active.formula}</Formula>
            </div>
            <div>{active.temperature} K</div>
            <div>観測 {active.status === "failed" ? "合成失敗" : logSigma(seen[hover! - 1])}</div>
            {truth && active.truth && <div>真値 {logSigma(active.truth.log_sigma)}</div>}
          </div>
        )}
      </div>
    </div>
  );
}

function Key({ color, dot, children }: { color: string; dot?: boolean; children: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        aria-hidden
        className={dot ? "size-2 rounded-full" : "h-0.5 w-4"}
        style={{ background: color }}
      />
      {children}
    </span>
  );
}
