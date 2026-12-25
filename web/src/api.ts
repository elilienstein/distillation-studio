import { useCallback, useEffect, useRef, useState } from "react";

export type Msg = { role: string; content: string };
export type Criterion = { name: string; description: string };
export type Counts = { total: number; missing: number; unsplit: number; train: number; preference: number; test: number };
export type Cloud = { pod_id?: string; cost_per_hour?: number; rented_at?: number; released_at?: number; open?: boolean };
export type Job = {
  id: string; kind: string; status: string; stage: string; done: number; total: number; error: string | null;
  created: number; started: number; finished: number | null; cloud: Cloud | null;
};
export type StudioEvent = { id: number; ts: number; type: string; data: any };
export type Dataset = {
  id: string; name: string; source: string; meta: any; created: number; counts: Counts; job: Job | null; runs: number;
};
export type CriterionResult = { name: string; tuned: number; tie: number; opponent: number; tuned_mean: number; opponent_mean: number };
export type Result = {
  n: number; tuned: number; tie: number; opponent: number; rate: number; interval: [number, number]; criteria: CriterionResult[];
};
export type Run = {
  id: string; name: string; method: "sft" | "dpo"; base_model: string; dataset_id: string; parent_id: string | null;
  params: any; compute: any; created: number; has_model: boolean; folder: string; train_job: Job | null; judge_job: Job | null;
  results: { reference?: Result; base?: Result }; pairs: number; outputs: number;
};
export type ProjectInfo = { id: string; name: string; task: string; system_prompt: string; rubric: Criterion[]; created: number };
export type Project = ProjectInfo & { datasets: Dataset[]; runs: Run[] };
export type Model = {
  id: string; params: number | null; downloads: number | null; license: string | null; gated: boolean; chat: boolean | null;
  problem: string | null; memory_gb: number | null; size_bytes?: number;
};
export type Gpu = { id: string; name: string; memory_gb: number; prices: Record<string, number>; availability?: string };
export type Llm = { provider: string; model: string; base_url: string };
export type Settings = {
  secrets: Record<string, "environment" | "saved" | null>; writer: Llm; judge: Llm;
  computer: { device: "cuda" | "mps" | "cpu"; name: string; memory_gb: number; ready: boolean };
  setup_job: Job | null; version: string;
};

export async function api<T = any>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "X-Studio": "1" };
  const form = body instanceof FormData;
  if (body !== undefined && !form) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { method, headers, body: form ? body : body === undefined ? undefined : JSON.stringify(body) });
  } catch {
    throw new Error("The studio isn't responding. Check that it is still running in the terminal.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error ?? `Request failed (${res.status})`);
  return data;
}

export const active = (job: Job | null | undefined) => !!job && (job.status === "running" || job.status === "queued");

/** Load something, and keep reloading it while `every` returns a delay. */
export function useLoad<T>(path: string | null, every?: (data: T) => number | false) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const everyRef = useRef(every);
  everyRef.current = every;
  useEffect(() => {
    if (!path) return;
    let live = true;
    let timer: number | undefined;
    const run = async () => {
      let delay: number | false = false;
      try {
        const next = await api<T>("GET", path);
        if (!live) return;
        setData(next);
        setError(null);
        delay = everyRef.current?.(next) ?? false;
      } catch (e) {
        if (!live) return;
        setError((e as Error).message);
        delay = everyRef.current ? 5000 : false;
      }
      if (delay) timer = window.setTimeout(run, delay);
    };
    run();
    return () => { live = false; clearTimeout(timer); };
  }, [path, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, reload };
}

/** Follow a job's events, fetching only the new ones each time. */
export function useJob(id: string | null | undefined) {
  const [state, setState] = useState<{ id?: string; job: Job | null; events: StudioEvent[] }>({ job: null, events: [] });
  useEffect(() => {
    if (!id) return;
    let live = true;
    let timer: number | undefined;
    let events: StudioEvent[] = [];
    const run = async () => {
      let again = true;
      try {
        const job = await api<Job & { events: StudioEvent[] }>("GET", `/jobs/${id}?after=${events.at(-1)?.id ?? 0}`);
        if (!live) return;
        events = [...events, ...job.events];
        setState({ id, job, events });
        again = active(job) || job.events.length === 5000;
      } catch { /* keep trying; the page shows the connection error */ }
      if (live && again) timer = window.setTimeout(run, 1500);
    };
    run();
    return () => { live = false; clearTimeout(timer); };
  }, [id]);
  return state.id === id ? state : { job: null, events: [] };
}

/** Run an action once at a time and keep its error message. */
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try { await fn(); return true; } catch (e) { setError((e as Error).message); return false; } finally { setBusy(false); }
  };
  return { busy, error, act, setError };
}

export const num = (n: number) => n.toLocaleString("en-US");
export const compact = (n: number) => Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(n);
export const pct = (x: number) => `${Math.round(x * 100)}%`;
export const money = (x: number) => `$${x.toFixed(2)}`;
export const plural = (n: number, one: string, many = one + "s") => `${num(n)} ${n === 1 ? one : many}`;
export const when = (ts: number) => new Date(ts * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
export function duration(seconds: number) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}m ${s % 60}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
}
