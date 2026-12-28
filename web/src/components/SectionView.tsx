import { lazy, Suspense, useState, type FormEvent } from "react";
import { useSection, type SectionQuery } from "../lib/api";
import { methodName } from "../lib/format";
import type { Experiment, Meta, Method } from "../lib/types";
import { Diagram } from "./Diagram";
import { Notice } from "./ui";

// Three.js is large and only this view needs it.
const Prism = lazy(() => import("./Prism"));

const VIEWS = { ternary: "三元断面", path: "温度–組成", prism: "三角柱（3D）" } as const;
type View = keyof typeof VIEWS;

interface Props {
  runId: string;
  meta: Meta;
  truth: boolean;
  experiments: Experiment[];
  selected: Experiment | null;
  onSelect: (experiment: number) => void;
}

function prepared(e: Experiment | null, two: boolean): SectionQuery | null {
  const members = two ? e?.path : e?.section;
  if (!e || !members || e.temperature === null || !e.method) return null;
  return { members, temperature: e.temperature, method: e.method, experiment: e.experiment };
}

export function SectionView({ runId, meta, truth, experiments, selected, onSelect }: Props) {
  const { live } = meta;
  const [view, setView] = useState<View>("ternary");
  const two = view === "path";
  // A custom section stays until another experiment is selected.
  const base = selected?.experiment ?? null;
  const [custom, setCustom] = useState<{
    base: number | null;
    two: SectionQuery | null;
    three: SectionQuery | null;
  }>({ base: null, two: null, three: null });
  const own = custom.base === base ? custom[two ? "two" : "three"] : null;
  const query = own ?? prepared(selected, two);
  const section = useSection(runId, live, query, experiments.length);
  return (
    <div>
      <div role="group" aria-label="断面の種類" className="mb-3 flex gap-1">
        {(Object.keys(VIEWS) as View[]).map((v) => (
          <button
            key={v}
            aria-pressed={v === view}
            className={`rounded-md px-3 py-1 ${
              v === view ? "bg-fg text-bg" : "text-muted hover:bg-surface"
            }`}
            onClick={() => setView(v)}
          >
            {VIEWS[v]}
          </button>
        ))}
      </div>
      {live && (
        <SectionForm
          key={`${view} ${query ? Object.values(query).join() : ""}`}
          view={view}
          query={query}
          onSubmit={(q) =>
            setCustom({
              base,
              two: two ? q : custom.base === base ? custom.two : null,
              three: two ? (custom.base === base ? custom.three : null) : q,
            })
          }
        />
      )}
      {!query && (
        <Notice>
          この実験には自動で切れる断面がありません。
          {live ? "端成分を入力すると表示します。" : "別の実験を選んでください。"}
        </Notice>
      )}
      {section.error && !section.stale && <Notice>断面を計算できません: {section.error}</Notice>}
      {section.stale && <Notice>断面を計算しています。数秒かかることがあります。</Notice>}
      {section.data && !section.stale && query && (
        <>
          {view === "prism" ? (
            <Suspense fallback={<Notice>3D 表示を読み込んでいます。</Notice>}>
              <Prism
                runId={runId}
                meta={meta}
                query={query}
                placed={section.data.experiments}
                truth={truth}
                experiments={experiments}
                selected={selected}
                onSelect={onSelect}
              />
            </Suspense>
          ) : (
            <Diagram
              data={section.data}
              truth={truth}
              experiments={experiments}
              selected={base}
              onSelect={onSelect}
            />
          )}
        </>
      )}
    </div>
  );
}

interface FormProps {
  view: View;
  query: SectionQuery | null;
  onSubmit: (q: SectionQuery) => void;
}

function SectionForm({ view, query, onSubmit }: FormProps) {
  const names = view === "path" ? ["左", "右"] : ["左下", "右下", "上"];
  const [members, setMembers] = useState(
    query?.members ?? (view === "path" ? ["Li3PS4", "Li4GeS4"] : ["Li2S", "P2S5", "LiCl"]),
  );
  const [temperature, setTemperature] = useState(query?.temperature ?? 800);
  const [method, setMethod] = useState<Method>(query?.method ?? "solid_state");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    onSubmit({ members, temperature, method, experiment: null });
  };
  // In the prism the third member is a corner like the others.
  const label = (i: number) => (view === "prism" ? `端成分 ${i + 1}` : names[i]);
  return (
    <form onSubmit={submit} className="mb-3 flex flex-wrap items-end gap-2">
      {members.map((m, i) => (
        <label key={i} className="min-w-20 flex-1 text-xs text-muted">
          {label(i)}
          <input
            className="field block w-full text-sm text-fg"
            value={m}
            required
            spellCheck={false}
            onChange={(e) => setMembers(members.map((v, j) => (j === i ? e.target.value : v)))}
          />
        </label>
      ))}
      {view === "ternary" && (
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
      )}
      <label className="text-xs text-muted">
        方法
        <select
          className="field block text-sm text-fg"
          value={method}
          onChange={(e) => setMethod(e.target.value as Method)}
        >
          {(["solid_state", "milling"] as const).map((m) => (
            <option key={m} value={m}>
              {methodName(m)}
            </option>
          ))}
        </select>
      </label>
      <button className="field px-3 font-medium hover:bg-surface">表示</button>
    </form>
  );
}
