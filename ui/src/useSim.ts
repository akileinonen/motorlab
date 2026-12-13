// Fetch a simulation result for the last *valid* design (evaluation.design)
// and a set of options. Re-fetches when either changes, aborts superseded
// requests, and keeps the previous data on screen while loading.
import { useEffect, useRef, useState } from "react";
import { useStore } from "./store";
import type { Design } from "./types";
import { ApiError } from "./api";

export interface SimState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
}

const cache = new Map<string, unknown>();

export function useSim<T, O>(
  name: string,
  fetcher: (design: Design, opts: O, signal: AbortSignal) => Promise<T>,
  opts: O,
  enabled = true,
): SimState<T> {
  const design = useStore((s) => s.evaluation?.design ?? null);
  const epoch = useStore((s) => s.backendEpoch);
  const key = design ? `${epoch}|${name}|${JSON.stringify(opts)}|${JSON.stringify(design)}` : "";
  const [state, setState] = useState<SimState<T>>({ data: null, loading: false, error: null });
  const fetchRef = useRef(fetcher);
  fetchRef.current = fetcher;

  useEffect(() => {
    if (!design || !enabled) return;
    const hit = cache.get(key) as T | undefined;
    if (hit !== undefined) {
      setState({ data: hit, loading: false, error: null });
      return;
    }
    const ctl = new AbortController();
    setState((s) => ({ ...s, loading: true, error: null }));
    const t = setTimeout(() => {
      fetchRef.current(design, opts, ctl.signal).then(
        (data) => {
          if (cache.size > 40) cache.delete(cache.keys().next().value as string);
          cache.set(key, data);
          setState({ data, loading: false, error: null });
        },
        (e: Error) => {
          if (e.name === "AbortError") return;
          // an outage is shown once, by the app banner, and results are fetched again when the server is back
          const down = e instanceof ApiError && e.kind === "network";
          if (down) useStore.getState().reportServerDown(e.message);
          setState((s) => ({ data: s.data, loading: false, error: down ? null : e.message }));
        },
      );
    }, 120);
    return () => { clearTimeout(t); ctl.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, enabled]);

  return state;
}
