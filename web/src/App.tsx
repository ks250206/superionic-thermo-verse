import { useEffect, useState } from "react";
import { RunList } from "./components/RunList";
import { RunPage } from "./components/RunPage";
import { Notice } from "./components/ui";
import { useMeta } from "./lib/api";

const runFromHash = () => /^#\/run\/([\w-]+)$/.exec(location.hash)?.[1] ?? null;

function useRunId(): string | null {
  const [id, setId] = useState(runFromHash);
  useEffect(() => {
    const update = () => {
      setId(runFromHash());
      scrollTo(0, 0);
    };
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  return id;
}

function useTruthSetting(): [boolean, (v: boolean) => void] {
  const [on, setOn] = useState(() => localStorage.getItem("truth") === "1");
  const set = (v: boolean) => {
    localStorage.setItem("truth", v ? "1" : "0");
    setOn(v);
  };
  return [on, set];
}

export default function App() {
  const meta = useMeta();
  const id = useRunId();
  const [truth, setTruth] = useTruthSetting();
  return (
    <div className="mx-auto max-w-[1280px] px-4 pb-16 sm:px-6">
      <header className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 py-4">
        <h1 className="font-semibold">
          <a href="#/">superionic-thermo-verse</a>
        </h1>
        <label className="flex cursor-pointer items-center gap-2">
          <input
            type="checkbox"
            checked={truth}
            onChange={(e) => setTruth(e.target.checked)}
            className="size-4 accent-[var(--fg)]"
          />
          真値も表示
          <span className="text-muted">（オフでは LLM が見た情報だけ）</span>
        </label>
      </header>
      <main>
        {meta.error && (
          <Notice>
            データを読み込めません（{meta.error}）。viewer が起動しているか確認してください。
          </Notice>
        )}
        {meta.data &&
          (id ? (
            <RunPage key={id} id={id} live={meta.data.live} truth={truth} />
          ) : (
            <RunList live={meta.data.live} truth={truth} />
          ))}
      </main>
      <footer className="mt-12 text-xs text-muted">
        相、エネルギー、導電率はすべて合成値です。実在の材料を予測するものではありません。
      </footer>
    </div>
  );
}
