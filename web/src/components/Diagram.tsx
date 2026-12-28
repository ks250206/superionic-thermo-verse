import { useMemo, useState } from "react";
import { logSigma, methodName, scaleColor, seriesText, subscript } from "../lib/format";
import {
  area,
  labelPoint,
  place,
  placeLabels,
  ticks,
  triangle,
  type Box,
  type Point,
} from "../lib/geometry";
import type { Experiment, Pair, SectionDocument } from "../lib/types";
import { ScaleLegend, SeriesList, Swatch, useWidth } from "./ui";

interface Props {
  data: SectionDocument;
  truth: boolean;
  experiments: Experiment[];
  selected: number | null;
  onSelect: (experiment: number) => void;
}

interface Frame {
  width: number;
  height: number;
  /** Screen position of an outline point. */
  toScreen: (p: Pair) => Point;
  corners: Point[];
}

const PLOT = { left: 48, right: 16, top: 14, bottom: 46 };

function frame(width: number, data: SectionDocument): Frame {
  if (data.members.length === 3) {
    const t = triangle(width, 34, 26, 30);
    const toScreen = ([b, c]: Pair) => place(t, [1 - b - c, b, c]);
    return { width, height: t.height, toScreen, corners: t.corners };
  }
  const [lo, hi] = data.temperatures;
  const height = Math.min(width * 0.8, 500);
  const w = width - PLOT.left - PLOT.right;
  const h = height - PLOT.top - PLOT.bottom;
  const toScreen = ([x, t]: Pair) => ({
    x: PLOT.left + x * w,
    y: PLOT.top + (1 - (t - lo) / (hi - lo)) * h,
  });
  const corners = [toScreen([0, lo]), toScreen([1, lo]), toScreen([1, hi]), toScreen([0, hi])];
  return { width, height, toScreen, corners };
}

const path = (loop: readonly Point[]) => `M${loop.map((p) => `${p.x},${p.y}`).join("L")}Z`;

const LABEL = {
  fill: "var(--fg)",
  stroke: "var(--bg)",
  strokeWidth: 3,
  paintOrder: "stroke",
} as const;
const CORNER = { fill: "var(--fg)", fontSize: 12, fontWeight: 600 };

/** A ternary section, or composition against temperature. */
export function Diagram({ data, truth, experiments, selected, onSelect }: Props) {
  const [ref, width] = useWidth();
  const [region, setRegion] = useState<number | null>(null);
  const ternary = data.members.length === 3;
  const f = frame(Math.min(width, 620), data);
  const byNumber = new Map(experiments.map((e) => [e.experiment, e]));

  // Repeats at one place share a marker.
  const spots = useMemo(() => {
    const out = new Map<string, { at: Pair; numbers: number[] }>();
    for (const e of data.experiments) {
      const at: Pair = ternary ? [e.at[1]!, e.at[2]!] : [e.at[1]!, e.temperature];
      const spot = out.get(at.join()) ?? { at, numbers: [] };
      spot.numbers.push(e.experiment);
      out.set(at.join(), spot);
    }
    return [...out.values()];
  }, [data, ternary]);

  // One row and one label per phase: a solid solution has many compositions.
  const compounds = useMemo(() => {
    const sorted = data.compounds.toSorted((a, b) => b.log_sigma - a.log_sigma);
    const first = new Map(sorted.toReversed().map((c) => [c.series, c]));
    return { all: sorted, best: sorted.filter((c) => first.get(c.series) === c) };
  }, [data]);

  const at = (w: number[]) => f.toScreen([w[1]!, w[2]!]);
  const obstacles: Box[] = [...(truth ? compounds.best.map((c) => at(c.at)) : [])]
    .concat(spots.map((s) => f.toScreen(s.at)))
    .map((p) => ({ x: p.x - 7, y: p.y - 7, w: 14, h: 14 }));
  const [a, b] = f.corners as [Point, Point];
  obstacles.push({ x: a.x, y: a.y - 1, w: b.x - a.x, h: 2 }); // keep labels off the base line
  const labels =
    truth && ternary
      ? placeLabels(
          compounds.best
            .filter((c) => Math.max(...c.at) < 0.9999)
            .map((c) => ({ ...at(c.at), text: seriesText(c.series) })),
          obstacles,
          { x: 0, y: 0, w: f.width, h: f.height },
        )
      : [];
  // Fields of the temperature section are named in place where the name fits.
  const names =
    truth && !ternary
      ? data.regions.flatMap((r, i) => {
          const loops = r.outline.map((l) =>
            l.map((p) => {
              const s = f.toScreen(p);
              return [s.x, s.y] satisfies Pair;
            }),
          );
          const text = r.phases.map(seriesText).join(" + ");
          const spot = labelPoint(loops);
          const tall = Math.abs(loops.reduce((sum, l) => sum + area(l), 0)) / (spot?.width ?? 1);
          return spot && textWidth(text) < spot.width - 6 && tall > 16
            ? [{ key: i, text, x: spot.at[0], y: spot.at[1] + 4 }]
            : [];
        })
      : [];
  const active = region === null ? null : data.regions[region];
  const off = experiments.length - data.experiments.length;
  const where = ternary ? `${data.temperatures[0]} K` : "温度–組成";
  const title = `${data.members.join("–")} の${ternary ? "擬三元断面" : "断面"}、${where}`;

  return (
    <div>
      <div ref={ref} className="flex justify-center">
        {width > 0 && (
          <svg
            width={f.width}
            height={f.height}
            role="img"
            aria-label={title}
            onPointerLeave={() => setRegion(null)}
          >
            {truth &&
              data.regions.map((r, i) => (
                <path
                  key={i}
                  data-region
                  d={r.outline.map((l) => path(l.map(f.toScreen))).join("")}
                  fillRule="evenodd"
                  fill={region === i ? "var(--region-active)" : "var(--region)"}
                  stroke="var(--border-strong)"
                  strokeWidth={1}
                  strokeLinejoin="round"
                  onPointerEnter={() => setRegion(i)}
                />
              ))}
            <path d={path(f.corners)} fill="none" stroke="var(--fg)" pointerEvents="none" />
            {ternary ? (
              f.corners.map((p, i) => (
                <text
                  key={i}
                  x={p.x}
                  y={p.y + (i === 2 ? -10 : 20)}
                  textAnchor="middle"
                  style={CORNER}
                >
                  {subscript(data.members[i]!)}
                </text>
              ))
            ) : (
              <Axes data={data} f={f} />
            )}
            {truth &&
              compounds.all.map((c, i) => {
                const p = at(c.at);
                const line = c.series.includes(":") || c.series.length < 3;
                return (
                  <circle
                    key={i}
                    cx={p.x}
                    cy={p.y}
                    r={line ? 5 : 3.5}
                    fill={scaleColor(c.log_sigma)}
                    stroke="var(--bg)"
                    strokeWidth={line ? 1.5 : 0.75}
                  >
                    <title>{`${seriesText(c.series)}: ${logSigma(c.log_sigma)}`}</title>
                  </circle>
                );
              })}
            {names.map((n) => (
              <text
                key={n.key}
                x={n.x}
                y={n.y}
                textAnchor="middle"
                pointerEvents="none"
                style={LABEL}
              >
                {n.text}
              </text>
            ))}
            {spots.map((s) => {
              const p = f.toScreen(s.at);
              const on = selected !== null && s.numbers.includes(selected);
              const shown = on ? selected : s.numbers[0]!;
              const e = byNumber.get(shown);
              // A sample made by the other method does not follow this diagram.
              const other = e?.method !== data.method;
              return (
                <g key={shown} className="cursor-pointer" onClick={() => onSelect(shown)}>
                  {(!truth || !ternary) && (
                    <circle cx={p.x} cy={p.y} r={5} fill={scaleColor(e?.observed.log_sigma)} />
                  )}
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={on ? 10 : 7.5}
                    fill="transparent"
                    stroke="var(--series-2)"
                    strokeWidth={on ? 3 : 1.75}
                    strokeDasharray={other ? "3 2.5" : undefined}
                  />
                  <title>{s.numbers.map((n) => describe(byNumber.get(n))).join("\n")}</title>
                </g>
              );
            })}
            {labels.map((l) => (
              <text
                key={l.text}
                x={l.x}
                y={l.y}
                textAnchor={l.anchor}
                pointerEvents="none"
                style={LABEL}
              >
                {l.text}
              </text>
            ))}
          </svg>
        )}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-muted">
        <span className="flex items-center gap-1.5">
          <span
            aria-hidden
            className="size-3 rounded-full border-2"
            style={{ borderColor: "var(--series-2)" }}
          />
          実験した組成{off > 0 && `（ほか ${off} 件はこの断面の外）`}
        </span>
        {data.experiments.some((e) => e.method !== data.method) && (
          <span className="flex items-center gap-1.5">
            <span
              aria-hidden
              className="size-3 rounded-full border-2 border-dashed"
              style={{ borderColor: "var(--series-2)" }}
            />
            別の方法で合成
          </span>
        )}
        <ScaleLegend />
      </div>
      {truth && (
        <>
          <p className="mt-2 min-h-[3.2em] text-xs text-muted">
            {active ? (
              <>
                この領域の生成相: <SeriesList series={active.phases} />
              </>
            ) : (
              `領域にカーソルを合わせると生成相を表示します。${methodName(data.method)}での生成相です。`
            )}
          </p>
          <details className="mt-1">
            <summary className="text-xs text-muted">この断面に現れる相の表</summary>
            <PhaseTable data={data} best={compounds.best} />
          </details>
        </>
      )}
    </div>
  );
}

const textWidth = (text: string) =>
  Array.from(text).reduce((sum, c) => sum + (c.charCodeAt(0) > 0x2fff ? 11 : 6.2), 0);

function describe(e: Experiment | undefined): string {
  if (!e) return "";
  const value = e.status === "failed" ? "合成失敗" : logSigma(e.observed.log_sigma);
  return `${e.experiment}. ${e.formula} (${methodName(e.method)}、${e.temperature} K): ${value}`;
}

function Axes({ data, f }: { data: SectionDocument; f: Frame }) {
  const [lo, hi] = data.temperatures;
  const base = f.toScreen([0, lo]).y;
  return (
    <g>
      {ticks(lo, hi, 6).map((t) => {
        const p = f.toScreen([0, t]);
        return (
          <g key={t}>
            <line x1={p.x - 4} x2={p.x} y1={p.y} y2={p.y} stroke="var(--fg)" />
            <text x={p.x - 8} y={p.y + 4} textAnchor="end" className="num">
              {t}
            </text>
          </g>
        );
      })}
      <text x={4} y={11}>
        K
      </text>
      {[0.2, 0.4, 0.6, 0.8].map((x) => {
        const p = f.toScreen([x, lo]);
        return (
          <g key={x}>
            <line x1={p.x} x2={p.x} y1={base} y2={base + 4} stroke="var(--fg)" />
            <text x={p.x} y={base + 17} textAnchor="middle" className="num">
              {x}
            </text>
          </g>
        );
      })}
      <text x={f.toScreen([0, lo]).x} y={base + 36} style={CORNER}>
        {subscript(data.members[0]!)}
      </text>
      <text x={f.toScreen([0.5, lo]).x} y={base + 36} textAnchor="middle">
        右の端成分のモル分率
      </text>
      <text x={f.toScreen([1, lo]).x} y={base + 36} textAnchor="end" style={CORNER}>
        {subscript(data.members[1]!)}
      </text>
    </g>
  );
}

function PhaseTable({ data, best }: { data: SectionDocument; best: SectionDocument["compounds"] }) {
  const value = new Map(best.map((c) => [c.series, c.log_sigma]));
  const series = [...new Set(data.regions.flatMap((r) => r.phases))].toSorted(
    (a, b) => (value.get(b) ?? -99) - (value.get(a) ?? -99),
  );
  return (
    <table className="num mt-2 w-full text-left text-sm">
      {value.size > 0 && (
        <thead className="text-xs text-muted">
          <tr className="[&>th]:font-normal">
            <th>相</th>
            <th className="text-right">この断面での最大の log σ</th>
          </tr>
        </thead>
      )}
      <tbody>
        {series.map((s) => (
          <tr key={s} className="border-b border-line [&>td]:py-1">
            <td>
              <SeriesList series={[s]} />
            </td>
            {value.size > 0 && (
              <td className="text-right">
                {value.has(s) ? (
                  <span className="inline-flex items-center gap-2">
                    <Swatch value={value.get(s)} />
                    {logSigma(value.get(s))}
                  </span>
                ) : (
                  <span className="text-muted">組成が断面の外</span>
                )}
              </td>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
