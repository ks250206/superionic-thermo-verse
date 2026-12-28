import { useEffect, useRef, useState, type ReactNode } from "react";
import { describeSeries, formulaParts, scaleColor } from "../lib/format";

export function Formula({ children }: { children: string }) {
  return (
    <span className="whitespace-nowrap">
      {formulaParts(children).map((p, i) => (
        <span key={i}>
          {p.symbol}
          {p.count && <sub>{p.count}</sub>}
        </span>
      ))}
    </span>
  );
}

/** Name that is a formula only sometimes. */
export function Name({ value }: { value: { text: string; formula: boolean } }) {
  return value.formula ? <Formula>{value.text}</Formula> : <>{value.text}</>;
}

export function SeriesList({ series }: { series: readonly string[] }) {
  return series.map((s, i) => (
    <span key={s}>
      {i > 0 && " + "}
      <Name value={describeSeries(s)} />
    </span>
  ));
}

export function Notice({ children }: { children: ReactNode }) {
  return <p className="rounded-md bg-surface px-4 py-3 text-muted">{children}</p>;
}

/** Conductivity colour sample; always shown next to the number itself. */
export function Swatch({ value }: { value: number | null | undefined }) {
  return (
    <span
      aria-hidden
      className="inline-block size-2.5 shrink-0 rounded-full"
      style={{ background: scaleColor(value) }}
    />
  );
}

export function ScaleLegend() {
  return (
    <div className="flex items-center gap-2 text-xs text-muted">
      <span>log σ</span>
      <span className="num">−8 以下</span>
      <span className="flex gap-0.5" aria-hidden>
        {[0, 1, 2, 3, 4, 5, 6].map((i) => (
          <span
            key={i}
            className="h-2.5 w-4 rounded-xs"
            style={{ background: `var(--seq-${i})` }}
          />
        ))}
      </span>
      <span className="num">−2 以上</span>
    </div>
  );
}

/** Width of an element, so that charts draw at real pixel size. */
export function useWidth(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => entry && setWidth(entry.contentRect.width));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}
