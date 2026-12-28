import { useCallback, useEffect, useState } from "react";
import type { Meta, RunDocument, RunSummary, SectionDocument } from "./types";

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
  members: [string, string, string];
  temperature: number;
  /** Set when the section is the prepared one of an experiment. */
  experiment: number | null;
}

/** Static records only hold the prepared sections; the live server cuts any. */
export function useSection(
  id: string,
  live: boolean,
  query: SectionQuery | null,
  used: number,
): Loaded<SectionDocument> {
  const run = `runs/${encodeURIComponent(id)}`;
  let path: string | null = null;
  if (query && live) {
    const [a, b, c] = query.members;
    const params = new URLSearchParams({ a, b, c, t: String(query.temperature) });
    path = `${run}/section.json?${params.toString()}`;
  } else if (query && query.experiment !== null) {
    path = `${run}/sections/${query.experiment}.json`;
  }
  // New experiments may lie in the section on screen.
  return useDocument<SectionDocument>(path, used);
}
