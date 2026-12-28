import { useRuns } from "../lib/api";
import { logSigma, worldName } from "../lib/format";
import { Notice } from "./ui";

export function RunList({ live, truth }: { live: boolean; truth: boolean }) {
  const { data, error } = useRuns(live);
  if (error) return <Notice>実験一覧を読み込めません（{error}）。</Notice>;
  if (!data) return null;
  if (data.length === 0)
    return (
      <Notice>
        まだ実験がありません。<code>thermo-verse run new</code> で作ると、ここに表示されます。
      </Notice>
    );
  return (
    <section>
      <h2 className="mb-2">実験</h2>
      <div className="overflow-x-auto">
        <table className="num w-full min-w-[560px] text-left">
          <thead className="text-xs text-muted">
            <tr className="border-b border-line [&>th]:py-2 [&>th]:pr-4 [&>th]:font-normal">
              <th>探索者</th>
              <th>開始</th>
              <th className="text-right">実験数</th>
              <th className="text-right">最良の観測値</th>
              {truth && <th className="text-right">最良の真値</th>}
              {truth && <th>世界</th>}
            </tr>
          </thead>
          <tbody>
            {data.toReversed().map((r) => (
              <tr
                key={r.id}
                className="border-b border-line hover:bg-surface [&>td]:py-2.5 [&>td]:pr-4"
              >
                <td>
                  <a
                    href={`#/run/${r.id}`}
                    className="font-medium underline-offset-4 hover:underline"
                  >
                    {r.agent || "名前なし"}
                  </a>
                  <span className="ml-2 font-mono text-xs text-muted">{r.id}</span>
                </td>
                <td className="whitespace-nowrap text-muted">
                  {new Date(r.created_at).toLocaleString("ja-JP", {
                    dateStyle: "short",
                    timeStyle: "short",
                  })}
                </td>
                <td className="text-right">
                  {r.used} / {r.budget}
                </td>
                <td className="text-right">{r.used ? logSigma(r.best_seen) : "–"}</td>
                {truth && <td className="text-right">{logSigma(r.truth.best ?? undefined)}</td>}
                {truth && <td>{worldName(r.truth.world)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
