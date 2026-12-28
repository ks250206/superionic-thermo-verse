import { useMemo, useState, type FormEvent } from "react";
import { useSection, type SectionQuery } from "../lib/api";
import { describePhase, logSigma, scaleColor, subscript } from "../lib/format";
import { place, placeLabels, triangle, type Box } from "../lib/geometry";
import type { Experiment } from "../lib/types";
import { Formula, Notice, ScaleLegend, Swatch, useWidth } from "./ui";

interface Props {
  runId: string;
  live: boolean;
  truth: boolean;
  experiments: Experiment[];
  selected: Experiment | null;
  onSelect: (experiment: number) => void;
}

export function SectionView({ runId, live, truth, experiments, selected, onSelect }: Props) {
  // A custom section stays until another experiment is selected.
  const [custom, setCustom] = useState<{ base: number | null; query: SectionQuery } | null>(null);
  const base = selected?.experiment ?? null;
  const prepared: SectionQuery | null =
    selected?.section && selected.temperature !== null
      ? { members: selected.section, temperature: selected.temperature, experiment: base }
      : null;
  const query = custom && custom.base === base ? custom.query : prepared;
  const section = useSection(runId, live, query, experiments.length);
  return (
    <div>
      {live && (
        <SectionForm
          key={query ? `${query.members.join()}@${query.temperature}` : "none"}
          query={query}
          onSubmit={(q) => setCustom({ base, query: q })}
        />
      )}
      {!query && (
        <Notice>
          この実験には自動で切れる断面がありません。
          {live ? "端成分を3つ入力すると表示します。" : "別の実験を選んでください。"}
        </Notice>
      )}
      {section.error && <Notice>断面を計算できません: {section.error}</Notice>}
      {section.data && (
        <div className={section.stale ? "opacity-50" : undefined}>
          <Diagram
            data={section.data}
            truth={truth}
            experiments={experiments}
            selected={base}
            onSelect={onSelect}
          />
        </div>
      )}
    </div>
  );
}

function SectionForm({
  query,
  onSubmit,
}: {
  query: SectionQuery | null;
  onSubmit: (q: SectionQuery) => void;
}) {
  const [members, setMembers] = useState<[string, string, string]>(
    query?.members ?? ["Li2S", "P2S5", "LiCl"],
  );
  const [temperature, setTemperature] = useState(query?.temperature ?? 800);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    onSubmit({ members, temperature, experiment: null });
  };
  const names = ["左下", "右下", "上"];
  return (
    <form onSubmit={submit} className="mb-3 flex flex-wrap items-end gap-2">
      {members.map((m, i) => (
        <label key={i} className="min-w-20 flex-1 text-xs text-muted">
          {names[i]}
          <input
            className="field block w-full text-sm text-fg"
            value={m}
            required
            spellCheck={false}
            onChange={(e) =>
              setMembers(members.map((v, j) => (j === i ? e.target.value : v)) as typeof members)
            }
          />
        </label>
      ))}
      <label className="w-24 text-xs text-muted">
        合成温度 (K)
        <input
          type="number"
          min={300}
          max={1500}
          step="any"
          required
          className="field num block w-full text-sm text-fg"
          value={temperature}
          onChange={(e) => setTemperature(e.target.valueAsNumber)}
        />
      </label>
      <button className="field px-3 font-medium hover:bg-surface">断面を表示</button>
    </form>
  );
}

interface DiagramProps {
  data: NonNullable<ReturnType<typeof useSection>["data"]>;
  truth: boolean;
  experiments: Experiment[];
  selected: number | null;
  onSelect: (experiment: number) => void;
}

function Diagram({ data, truth, experiments, selected, onSelect }: DiagramProps) {
  const [ref, width] = useWidth();
  const [region, setRegion] = useState<number | null>(null);
  const size = Math.min(width, 620);
  const t = triangle(size, 34, 26, 30);
  const byNumber = new Map(experiments.map((e) => [e.experiment, e]));

  // Repeats at one composition share a marker.
  const spots = useMemo(() => {
    const out = new Map<string, { at: [number, number, number]; numbers: number[] }>();
    for (const e of data.experiments) {
      const key = e.at.join();
      const spot = out.get(key) ?? { at: e.at, numbers: [] };
      spot.numbers.push(e.experiment);
      out.set(key, spot);
    }
    return [...out.values()];
  }, [data]);

  const compounds = data.compounds.toSorted((a, b) => b.log_sigma - a.log_sigma);
  const corner = (at: [number, number, number]) => Math.max(...at) > 0.9999;
  const markers: Box[] = [...(truth ? compounds : []), ...spots].map((c) => {
    const p = place(t, c.at);
    return { x: p.x - 7, y: p.y - 7, w: 14, h: 14 };
  });
  const [a, b, c] = t.corners;
  markers.push({ x: a.x, y: a.y - 1, w: b.x - a.x, h: 2 }); // keep labels off the base line
  const labels = truth
    ? placeLabels(
        compounds
          .filter((c) => !corner(c.at))
          .map((c) => ({ ...place(t, c.at), text: subscript(describePhase(c.id).formula) })),
        markers,
        { x: 0, y: 0, w: t.width, h: t.height },
      )
    : [];
  const active = region === null ? null : data.regions[region];
  const off = experiments.length - data.experiments.length;

  return (
    <div>
      <div ref={ref} className="flex justify-center">
        {width > 0 && (
          <svg
            width={t.width}
            height={t.height}
            role="img"
            aria-label={`${data.members.join("–")} の擬三元断面、${data.temperature} K`}
            onPointerLeave={() => setRegion(null)}
          >
            {truth &&
              data.regions.map((r, i) => (
                <polygon
                  key={i}
                  points={r.polygon
                    .map((w) => place(t, w))
                    .map((p) => `${p.x},${p.y}`)
                    .join(" ")}
                  fill={region === i ? "var(--region-active)" : "var(--region)"}
                  stroke="var(--border-strong)"
                  strokeWidth={1}
                  strokeLinejoin="round"
                  onPointerEnter={() => setRegion(i)}
                />
              ))}
            <polygon
              points={[a, b, c].map((p) => `${p.x},${p.y}`).join(" ")}
              fill="none"
              stroke="var(--fg)"
              strokeWidth={1.25}
              pointerEvents="none"
            />
            <text x={a.x} y={a.y + 20} textAnchor="middle" style={CORNER}>
              {subscript(data.members[0])}
            </text>
            <text x={b.x} y={b.y + 20} textAnchor="middle" style={CORNER}>
              {subscript(data.members[1])}
            </text>
            <text x={c.x} y={c.y - 10} textAnchor="middle" style={CORNER}>
              {subscript(data.members[2])}
            </text>
            {truth &&
              compounds.map((cpd) => {
                const p = place(t, cpd.at);
                return (
                  <circle
                    key={cpd.id}
                    cx={p.x}
                    cy={p.y}
                    r={5}
                    fill={scaleColor(cpd.log_sigma)}
                    stroke="var(--bg)"
                    strokeWidth={1.5}
                  >
                    <title>{`${describePhase(cpd.id).formula}: ${logSigma(cpd.log_sigma)}`}</title>
                  </circle>
                );
              })}
            {spots.map((s) => {
              const p = place(t, s.at);
              const on = selected !== null && s.numbers.includes(selected);
              const first = s.numbers[0]!;
              return (
                <g
                  key={first}
                  className="cursor-pointer"
                  onClick={() => onSelect(on ? selected : first)}
                >
                  {!truth && (
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={5}
                      fill={scaleColor(byNumber.get(on ? selected : first)?.observed.log_sigma)}
                    />
                  )}
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={on ? 10 : 7.5}
                    fill="transparent"
                    stroke="var(--series-2)"
                    strokeWidth={on ? 3 : 1.75}
                  />
                  <title>
                    {s.numbers
                      .map((n) => {
                        const e = byNumber.get(n);
                        return `${n}. ${e?.formula} (${e?.temperature} K): ${
                          e?.status === "failed" ? "合成失敗" : logSigma(e?.observed.log_sigma)
                        }`;
                      })
                      .join("\n")}
                  </title>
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
                style={{
                  fill: "var(--fg)",
                  stroke: "var(--bg)",
                  strokeWidth: 3,
                  paintOrder: "stroke",
                }}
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
        <ScaleLegend />
      </div>
      {truth && (
        <>
          <p className="mt-2 min-h-[3.2em] text-xs text-muted">
            {active ? (
              <>
                この領域の生成相:{" "}
                {active.phases.map((id, i) => (
                  <span key={id}>
                    {i > 0 && " + "}
                    <Formula>{describePhase(id).formula}</Formula>
                  </span>
                ))}
              </>
            ) : (
              `領域にカーソルを合わせると生成相を表示します。${data.temperature} K での平衡です。`
            )}
          </p>
          <details className="mt-1">
            <summary className="text-xs text-muted">この断面で安定な化合物の表</summary>
            <table className="num mt-2 w-full text-left text-sm">
              <tbody>
                {compounds.map((x) => {
                  const d = describePhase(x.id);
                  return (
                    <tr key={x.id} className="border-b border-line [&>td]:py-1">
                      <td>
                        <Formula>{d.formula}</Formula>
                      </td>
                      <td className="text-muted">{d.kind}</td>
                      <td className="text-right">
                        <span className="inline-flex items-center gap-2">
                          <Swatch value={x.log_sigma} />
                          {logSigma(x.log_sigma)}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </details>
        </>
      )}
    </div>
  );
}

const CORNER = { fill: "var(--fg)", fontSize: 12, fontWeight: 600 };
