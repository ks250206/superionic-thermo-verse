import { useMemo, useState, type ReactNode } from "react";
import { useRun } from "../lib/api";
import { logSigma, worldName } from "../lib/format";
import { isExperiment, type Experiment, type Meta } from "../lib/types";
import { BestChart } from "./BestChart";
import { ElementMap } from "./ElementMap";
import { ExperimentDetail } from "./ExperimentDetail";
import { ExperimentTable } from "./ExperimentTable";
import { SectionView } from "./SectionView";
import { Formula, Notice, ScaleLegend } from "./ui";

const bestOf = (experiments: Experiment[]): Experiment | null =>
  experiments.reduce<Experiment | null>((best, e) => {
    const v = e.observed.log_sigma;
    if (v === null || v === undefined) return best;
    return best && best.observed.log_sigma! >= v ? best : e;
  }, null);

interface Props {
  id: string;
  meta: Meta;
  truth: boolean;
}

export function RunPage({ id, meta, truth }: Props) {
  const { live } = meta;
  const { data, error } = useRun(id, live);
  const [picked, setPicked] = useState<number | null>(null);
  const experiments = useMemo(() => data?.proposals.filter(isExperiment) ?? [], [data]);
  if (error) return <Notice>この実験を読み込めません（{error}）。</Notice>;
  if (!data) return null;

  // Follow the best sample until the reader picks one.
  const best = bestOf(experiments);
  const selected =
    experiments.find((e) => e.experiment === picked) ?? best ?? experiments.at(-1) ?? null;
  const number = selected?.experiment ?? null;
  const running = live && data.used < data.budget;

  return (
    <div>
      <nav className="text-xs text-muted">
        <a href="#/" className="underline-offset-4 hover:underline">
          実験一覧
        </a>
      </nav>
      <div className="mb-6 flex flex-wrap items-end gap-x-10 gap-y-3">
        <h2 className="text-xl!">{data.agent || data.id}</h2>
        <Fact label="使った実験">
          {data.used} / {data.budget}
          {running && <span className="ml-2 font-normal text-muted">更新を待っています</span>}
        </Fact>
        <Fact label="最良の観測値">
          {best ? (
            <>
              {logSigma(best.observed.log_sigma)}{" "}
              <span className="font-normal">
                <Formula>{best.formula}</Formula>
              </span>
            </>
          ) : (
            "–"
          )}
        </Fact>
        {truth && <Fact label="最良の真値">{logSigma(data.truth.best ?? undefined)}</Fact>}
        {truth && <Fact label="世界">{worldName(data.truth.world)}</Fact>}
      </div>

      {data.note && (
        <details className="-mt-3 mb-6 max-w-[80ch]">
          <summary className="text-xs text-muted">メモ</summary>
          <p className="mt-1 whitespace-pre-wrap">{data.note}</p>
        </details>
      )}

      {experiments.length === 0 ? (
        <Notice>まだ実験がありません。LLM が最初の提案をすると、ここに表示されます。</Notice>
      ) : (
        <div className="grid gap-x-10 gap-y-10 lg:grid-cols-2">
          <div className="min-w-0 space-y-10">
            <section>
              <h2 className="mb-1">最良値の推移（log σ、300 K）</h2>
              <BestChart
                experiments={experiments}
                budget={data.budget}
                truth={truth}
                selected={number}
                onSelect={setPicked}
              />
            </section>
            <section>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h2>使った元素（Li と S 以外）</h2>
                <ScaleLegend />
              </div>
              <ElementMap
                experiments={experiments}
                budget={data.budget}
                selected={number}
                onSelect={setPicked}
              />
            </section>
            {selected && (
              <section>
                <h2 className="mb-1">選択中の実験</h2>
                <ExperimentDetail e={selected} truth={truth} />
              </section>
            )}
          </div>
          <section className="min-w-0">
            <h2 className="mb-1">相図の断面</h2>
            <SectionView
              runId={id}
              meta={meta}
              truth={truth}
              experiments={experiments}
              selected={selected}
              onSelect={setPicked}
            />
          </section>
        </div>
      )}
      {data.proposals.length > 0 && (
        <section className="mt-10">
          <h2 className="mb-1">すべての提案</h2>
          <ExperimentTable
            proposals={data.proposals}
            truth={truth}
            selected={number}
            onSelect={setPicked}
          />
        </section>
      )}
    </div>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <div className="text-xs text-muted">{label}</div>
      <div className="font-medium">{children}</div>
    </div>
  );
}
