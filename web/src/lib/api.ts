import { useCallback, useEffect, useState } from "react";
import type { Meta, Method, RunDocument, RunSummary, SectionDocument } from "./types";

/** Paths are relative to the page, so the same build works under any base URL. */
async function get<T>(path: string): Promise<T> {
  const r = await fetch(`api/${path}`);
  if (!r.ok) {
    const body = (await r.json().catch(() => null)) as { detail?: unknown } | null;
    throw new Error(typeof body?.detail === "string" ? body.detail : `HTTP ${r.status}`);
  }
  return (await r.json()) as T;
}

export interface Loaded<T> {
  data: T | null;
  error: string | null;
  /** The data belongs to the previous path, whose replacement is still loading. */
  stale: boolean;
  reload: () => void;
}

/** Load a document again whenever its path or `stamp` changes. */
function useDocument<T>(path: string | null, stamp = 0): Loaded<T> {
  const [state, setState] = useState<{ path: string | null; data: T | null; error: string | null }>(
    { path: null, data: null, error: null },
  );
  const [version, setVersion] = useState(0);
  useEffect(() => {
    if (path === null) return;
    let current = true;
    get<T>(path).then(
      (data) => current && setState({ path, data, error: null }),
      (e: unknown) =>
        current &&
        setState({ path, data: null, error: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      current = false;
    };
  }, [path, stamp, version]);
  const reload = useCallback(() => setVersion((v) => v + 1), []);
  if (path === null) return { data: null, error: null, stale: false, reload };
  return { data: state.data, error: state.error, stale: state.path !== path, reload };
}

export const useMeta = () => useDocument<Meta>("meta.json");

export function useRuns(live: boolean): Loaded<RunSummary[]> {
  const runs = useDocument<RunSummary[]>("runs.json");
  const { reload } = runs;
  useEffect(() => {
    if (!live) return;
    const timer = setInterval(reload, 3000);
    return () => clearInterval(timer);
  }, [live, reload]);
  return runs;
}

export function useRun(id: string, live: boolean): Loaded<RunDocument> {
  const run = useDocument<RunDocument>(`runs/${encodeURIComponent(id)}.json`);
  const { reload } = run;
  useEffect(() => {
    if (!live) return;
    const events = new EventSource(`api/runs/${encodeURIComponent(id)}/events`);
    events.onmessage = reload;
    return () => events.close();
  }, [id, live, reload]);
  return run;
}

export interface SectionQuery {
  members: string[];
  /** Ignored for two members, whose section spans all temperatures. */
  temperature: number;
  method: Method;
  /** Set when the section is a prepared one of an experiment. */
  experiment: number | null;
}

/**
 * Static records only hold the prepared sections, under names that export_runs()
 * in viewer.py gives them; the live server cuts any.
 */
export function sectionPath(
  id: string,
  live: boolean,
  query: SectionQuery | null,
  layer: number | null = null,
): string | null {
  if (!query) return null;
  const run = `runs/${encodeURIComponent(id)}`;
  const two = query.members.length === 2;
  if (live) {
    const params = new URLSearchParams({ method: query.method });
    query.members.forEach((m, i) => params.set("abc"[i]!, m));
    if (!two) params.set("t", String(layer ?? query.temperature));
    if (layer !== null) params.set("coarse", "true");
    return `${run}/section.json?${params.toString()}`;
  }
  if (query.experiment === null) return null;
  const suffix = two ? "-path" : layer !== null ? `-${layer}` : "";
  return `${run}/sections/${query.experiment}${suffix}.json`;
}

export function useSection(
  id: string,
  live: boolean,
  query: SectionQuery | null,
  used: number,
): Loaded<SectionDocument> {
  // New experiments may lie in the section on screen.
  return useDocument<SectionDocument>(sectionPath(id, live, query), used);
}

interface Layers {
  key: string;
  layers: SectionDocument[];
  error: string | null;
}

/** The layers of a prism, in the order they arrive. */
export function useLayers(
  id: string,
  live: boolean,
  query: SectionQuery | null,
  temperatures: readonly number[],
): { layers: SectionDocument[]; error: string | null } {
  const paths = query ? temperatures.map((t) => sectionPath(id, live, query, t)) : [];
  const key = paths.join("\n");
  const [state, setState] = useState<Layers>({ key: "", layers: [], error: null });
  useEffect(() => {
    if (!key) return;
    let current = true;
    const update = (change: (s: Layers) => Partial<Layers>) => {
      if (!current) return;
      setState((s) => {
        const now = s.key === key ? s : { key, layers: [], error: null };
        return { ...now, ...change(now) };
      });
    };
    for (const path of key.split("\n")) {
      get<SectionDocument>(path).then(
        (layer) => {
          const t = layer.temperatures[0];
          update(({ layers }) => ({
            layers: [...layers.filter((l) => l.temperatures[0] !== t), layer],
          }));
        },
        (e: unknown) => update(() => ({ error: e instanceof Error ? e.message : String(e) })),
      );
    }
    return () => {
      current = false;
    };
  }, [key]);
  return state.key === key ? state : { layers: [], error: null };
}
