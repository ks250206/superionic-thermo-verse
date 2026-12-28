import { useMemo } from "react";
import { logSigma, scaleColor } from "../lib/format";
import type { Experiment } from "../lib/types";
import { useWidth } from "./ui";

const LABEL = 58;
const ROW = 20;

interface Props {
  experiments: Experiment[];
  budget: number;
  selected: number | null;
  onSelect: (experiment: number) => void;
}

/** Which elements each experiment used: shows where a search stays and where it moves on. */
export function ElementMap({ experiments, budget, selected, onSelect }: Props) {
  const [ref, width] = useWidth();
  const rows = useMemo(() => {
    const count = new Map<string, number>();
    for (const e of experiments)
      for (const el of e.elements)
        if (el !== "Li" && el !== "S") count.set(el, (count.get(el) ?? 0) + 1);
    return [...count].toSorted((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  }, [experiments]);
  const slot = Math.max(5, (width - LABEL) / Math.max(1, budget));
  const cell = Math.min(ROW - 3, slot - (slot > 8 ? 2 : 1));
  const x = (n: number) => LABEL + slot * (n - 0.5);
  const height = rows.length * ROW + 4;
  return (
    <div ref={ref} className="overflow-x-auto">
      <svg
        width={Math.max(width, LABEL + slot * budget)}
        height={height}
        role="img"
        aria-label="実験ごとに使った元素"
      >
        {selected !== null && (
          <rect
            x={x(selected) - slot / 2}
            width={slot}
            height={height}
            fill="var(--region-active)"
          />
        )}
        {rows.map(([el, n], i) => (
          <g key={el}>
            <text x={0} y={i * ROW + 15} style={{ fill: "var(--fg)", fontSize: 12 }}>
              {el}
            </text>
            <text x={LABEL - 12} y={i * ROW + 15} textAnchor="end">
              {n}
            </text>
            {experiments
              .filter((e) => e.elements.includes(el))
              .map((e) => (
                <rect
                  key={e.experiment}
                  x={x(e.experiment) - cell / 2}
                  y={i * ROW + 2 + (ROW - 3 - cell) / 2}
                  width={cell}
                  height={cell}
                  rx={2}
                  fill={e.status === "failed" ? "none" : scaleColor(e.observed.log_sigma)}
                  stroke={e.status === "failed" ? "var(--border-strong)" : "none"}
                  className="cursor-pointer"
                  onClick={() => onSelect(e.experiment)}
                >
                  <title>
                    {`${e.experiment}. ${e.formula} (${e.temperature} K): ${
                      e.status === "failed" ? "合成失敗" : logSigma(e.observed.log_sigma)
                    }`}
                  </title>
                </rect>
              ))}
          </g>
        ))}
      </svg>
    </div>
  );
}
