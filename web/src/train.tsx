import { useEffect, useMemo, useState } from "react";
import {
  active, api, compact, duration, money, plural, useAction, useJob, useLoad, when,
  type Gpu, type Model, type Project, type Run, type Settings,
} from "./api";
import { LineChart, type Series } from "./charts";
import { Dialog, ErrorNote, Field, Note, Progress, Status, stopJob, Tabs } from "./ui";

export function TrainTab({ project, reload }: { project: Project; reload: () => void }) {
  const [picked, setPicked] = useState<string | null>(null);
  const [form, setForm] = useState<{ method: "sft" | "dpo"; parent?: Run } | null>(null);
  const runs = [...project.runs].reverse();
  const current = runs.find((r) => r.id === picked) ?? runs[0];
  const ready = project.datasets.some((d) => d.counts.test && d.counts.train);
  const start = <button className="primary" disabled={!ready} onClick={() => setForm({ method: "sft" })}>Train a version</button>;
  return (
    <>
      {current ? (
        <>
          <div className="head"><h2>Versions</h2>{start}</div>
          <div className="split">
            <ul className="picker">
              {runs.map((r) => (
                <li key={r.id}><button aria-pressed={r.id === current.id} onClick={() => setPicked(r.id)}>
                  <b>{r.name}</b><span className="muted">{shortModel(r.base_model)}{r.method === "dpo" ? ", preference tuned" : ""}</span>
                  {r.train_job && <Status status={r.train_job.status} />}</button></li>
              ))}
            </ul>
            <RunView key={current.id} run={current} project={project} onContinue={(method) => setForm({ method, parent: current })} />
          </div>
        </>
      ) : (
        <div className="empty"><h2>{ready ? "Ready to train" : "Split a dataset first"}</h2>
          <p>{ready ? "Pick a small model and where to train it. Your test examples stay out of training." : "Training needs a dataset with a test set held back, so the results mean something."}</p>
          {ready ? start : <a className="button" href={`#/p/${project.id}/data`}>Go to data</a>}</div>
      )}
      {form && <TrainDialog project={project} initial={form} onClose={() => setForm(null)} onDone={(r) => { setForm(null); setPicked(r.id); reload(); }} />}
    </>
  );
}

export const shortModel = (id: string) => id.split("/").filter(Boolean).at(-1) ?? id;

function RunView({ run, project, onContinue }: { run: Run; project: Project; onContinue: (m: "sft" | "dpo") => void }) {
  const { job, events } = useJob(run.train_job?.id);
  const live = job ?? run.train_job;
  const parent = project.runs.find((r) => r.id === run.parent_id);
  const dataset = project.datasets.find((d) => d.id === run.dataset_id);
  const metrics = events.filter((e) => e.type === "metric");
  const total = metrics.at(-1)?.data.total_steps ?? 1;
  const pick = (key: string): [number, number][] => metrics.filter((e) => key in e.data.values).map((e) => [e.data.step, e.data.values[key]]);
  const loss: Series[] = [
    { name: run.method === "dpo" ? "Preference loss" : "Training loss", color: "var(--series-1)", points: pick("loss") },
    { name: "Loss on unseen examples", color: "var(--series-2)", points: pick("eval_loss"), dots: true },
  ];
  const unseen = loss[1].points.map((p) => p[1]);
  const lowest = unseen.indexOf(Math.min(...unseen));
  const cloud = live?.cloud;
  const cost = cloud?.cost_per_hour && cloud.rented_at ? cloud.cost_per_hour * ((cloud.released_at ?? Date.now() / 1000) - cloud.rented_at) / 3600 : null;
  const log = events.filter((e) => ["log", "warning"].includes(e.type));
  return (
    <div className="stack">
      <section className="panel">
        <div className="head"><h3>{run.name}</h3>{live && <Status status={live.status} />}</div>
        {live && active(live) && <Progress job={live} onStop={() => stopJob(live)} />}
        <ErrorNote>{live?.error && <span className="pre">{live.error}</span>}</ErrorNote>
        {log.filter((e) => e.type === "warning").map((e) => <Note key={e.id} title="Note">{e.data.message}</Note>)}
        <dl className="facts">
          <div><dt>Model</dt><dd>{run.base_model}</dd></div>
          <div><dt>Method</dt><dd>{run.method === "dpo" ? "Preference tuning (DPO)" : "Fine-tuning (LoRA)"}{parent && `, continuing ${parent.name}`}</dd></div>
          <div><dt>Data</dt><dd>{dataset?.name}</dd></div>
          <div><dt>Where</dt><dd>{run.compute.kind === "local" ? "This computer" : `RunPod, ${run.compute.gpu_name}`}</dd></div>
          {cost !== null && <div><dt>GPU cost{cloud!.open ? " so far" : ""}</dt><dd className="tnum">about {money(cost)} at {money(cloud!.cost_per_hour!)}/hour</dd></div>}
          {live?.finished && <div><dt>Took</dt><dd>{duration(live.finished - live.started)}</dd></div>}
          <div><dt>Settings</dt><dd>{plural(run.params.epochs, "epoch")}, learning rate {run.params.learning_rate}, rank {run.params.lora_r}</dd></div>
        </dl>
      </section>
      {metrics.length > 0 && (
        <section className="panel">
          <LineChart title={run.method === "dpo" ? "Preference loss" : "Loss"} series={loss} xMax={total} xLabel="Step" />
          {unseen.length > 1 && lowest < unseen.length - 1 && !active(live) && (
            <Note title="Signs of memorising">Loss on unseen examples was lowest after pass {lowest + 1} and rose afterwards. Try fewer epochs or more data.</Note>)}
          {run.method === "dpo" && <LineChart title="Share of pairs ranked correctly" series={[{ name: "Ranked correctly", color: "var(--series-1)", points: pick("rewards/accuracies") }]} xMax={total} xLabel="Step" />}
        </section>
      )}
      {run.has_model && !active(live) && (
        <section className="panel">
          <h3>Next</h3>
          <div className="actions">
            <a className="button primary" href={`#/p/${project.id}/results`}>See results</a>
            <button onClick={() => onContinue("sft")}>Keep training this version</button>
            <button disabled={run.pairs < 8} onClick={() => onContinue("dpo")}>Preference tune</button>
          </div>
          <p className="muted">{run.pairs ? `${plural(run.pairs, "preference pair")} available from this version's comparisons${run.pairs < 8 ? "; at least 8 are needed" : ""}.` : "Preference tuning becomes available once this version has been compared."}</p>
          <Field label="Saved adapter" hint={<>A LoRA adapter for {run.base_model}. Load both together with PEFT, or merge them for other tools.</>}>
            {(id) => <input id={id} readOnly value={run.folder} onFocus={(e) => e.target.select()} />}</Field>
        </section>
      )}
      {log.length > 0 && <details className="panel"><summary>Log</summary>{log.map((e) => <p key={e.id} className="log"><span className="muted tnum">{when(e.ts)}</span> {e.data.message}</p>)}</details>}
    </div>
  );
}

const DEFAULTS = {
  sft: { epochs: 3, learning_rate: 0.0002 },
  dpo: { epochs: 1, learning_rate: 0.00002 },
};
type Picked = { id: string; params: number | null; memory_gb: number | null; local?: boolean };

function TrainDialog({ project, initial, onClose, onDone }: {
  project: Project; initial: { method: "sft" | "dpo"; parent?: Run }; onClose: () => void; onDone: (r: Run) => void;
}) {
  const { method, parent } = initial;
  const sets = project.datasets.filter((d) => d.counts.test && d.counts.train);
  const { data: settings } = useLoad<Settings>("/settings");
  const [name, setName] = useState(parent ? `${parent.name} ${method === "dpo" ? "+ preferences" : "continued"}` : `Version ${project.runs.length + 1}`);
  const [datasetId, setDatasetId] = useState(parent?.dataset_id ?? sets[0]?.id);
  const [model, setModel] = useState<Picked | null>(null);
  const [where, setWhere] = useState<"local" | "runpod">("local");
  const [gpu, setGpu] = useState<{ gpu: Gpu; cloud: string } | null>(null);
  const [hours, setHours] = useState(3);
  const [params, setParams] = useState({
    ...DEFAULTS[method], batch_size: 2, grad_accum: 4, max_length: 1024, max_new_tokens: 512, lora_r: 16, lora_alpha: 32,
    dpo_beta: 0.1, load_in_4bit: true, include_base: true, auto_judge: true,
  });
  const { busy, error, act } = useAction();
  useEffect(() => {
    if (!parent) return;
    const id = parent.base_model;
    setModel({ id, params: null, memory_gb: null });
    if (!id.startsWith("/")) api<Model[]>("GET", `/models/search?q=${encodeURIComponent(id)}`).then((r) => setModel(r.find((m) => m.id === id) ?? { id, params: null, memory_gb: null })).catch(() => {});
  }, [parent]);
  useEffect(() => { if (settings && settings.computer.device === "cpu" && settings.secrets.runpod) setWhere("runpod"); }, [settings]);

  const disk = Math.min(1000, Math.max(50, Math.ceil(45 + ((model?.params ?? 8e9) * 2.6) / 1e9)));
  const pc = settings?.computer;
  const tooBig = where === "local" && pc && model?.memory_gb && (pc.device === "cpu" ? (model.params ?? 0) > 1e9 : model.memory_gb > pc.memory_gb);
  const price = gpu ? gpu.gpu.prices[gpu.cloud] : 0;
  const ready = model && datasetId && (where === "local" ? pc?.ready : gpu);
  const submit = () => act(async () => onDone(await api("POST", `/projects/${project.id}/runs`, {
    name, dataset_id: datasetId, method, max_cost: where === "runpod" ? price * hours : null, base_model: model!.id, parent_id: parent?.id ?? null, params,
    compute: where === "local" ? { kind: "local" } : { kind: "runpod", gpu_id: gpu!.gpu.id, gpu_name: gpu!.gpu.name, cloud: gpu!.cloud, max_hours: hours, disk_gb: disk },
  })));
  const field = (key: keyof typeof params, label: string, hint?: string, step: number | "any" = 1) => (
    <Field label={label} hint={hint}>{(id) => <input id={id} type="number" min={0} step={step} value={params[key] as number} onChange={(e) => setParams({ ...params, [key]: +e.target.value })} />}</Field>
  );
  const check = (key: "load_in_4bit" | "include_base" | "auto_judge", label: string) => (
    <label className="check"><input type="checkbox" checked={params[key]} onChange={(e) => setParams({ ...params, [key]: e.target.checked })} />{label}</label>
  );
  return (
    <Dialog title={method === "dpo" ? "Preference tune" : parent ? "Keep training" : "Train a version"} onClose={onClose} wide>
      {/* Starting a run can cost money, so only the button at the end may do it, never Enter in a field. */}
      <form onSubmit={(e) => { e.preventDefault(); submit(); }} onKeyDown={(e) => { if (e.key === "Enter" && e.target instanceof HTMLInputElement) e.preventDefault(); }}>
        {method === "dpo" && <p>Trains on {plural(parent!.pairs, "pair")} where one answer beat the other in {parent!.name}'s comparisons on the preference set. The test set is not involved.</p>}
        <div className="grid">
          <Field label="Name">{(id) => <input id={id} required value={name} onChange={(e) => setName(e.target.value)} />}</Field>
          <Field label="Dataset">{(id) => <select id={id} disabled={method === "dpo"} value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>{sets.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.counts.train} training)</option>)}</select>}</Field>
        </div>
        <h3>Starting model</h3>
        {parent ? <p>{parent.name}, built on {parent.base_model}</p> : <ModelPicker value={model} onChange={setModel} />}
        <h3>Where to train</h3>
        <Tabs label="Where to train" value={where} onChange={setWhere} options={[["local", "This computer"], ["runpod", "RunPod"]]} />
        {where === "local" ? pc && (
          <>
            <p>{pc.name}{pc.device === "cuda" ? `, ${pc.memory_gb} GB` : `, ${pc.memory_gb} GB of memory`}</p>
            {!pc.ready && <Note title="Not set up yet">Install the training libraries in <a href="#/settings">Settings</a>.</Note>}
            {pc.device === "cpu" && <Note title="No supported GPU found">Training on the processor works, but is only practical for models under about 0.5 billion parameters and a small dataset.</Note>}
            {pc.device === "mps" && <Note title="Apple GPU">Works without 4-bit loading, so it needs more memory than the estimate and is slower than an NVIDIA GPU.</Note>}
            {tooBig && <Note title="Probably too large">This model needs more than this computer has. Pick a smaller one or use RunPod.</Note>}
          </>
        ) : settings?.secrets.runpod ? (
          <>
            <GpuPicker need={params.load_in_4bit ? model?.memory_gb ?? null : model?.params ? model.params * 2.45e-9 + 2 : null} value={gpu} onChange={setGpu} />
            <Field label="Stop after at most (hours)" hint="RunPod stops the GPU at this time even if this computer is off. Results not yet downloaded by then are lost.">
              {(id) => <input id={id} type="number" min={0.25} max={48} step={0.25} value={hours} onChange={(e) => setHours(+e.target.value)} />}</Field>
          </>
        ) : <Note title="Add your RunPod key">Create an API key in the RunPod console and save it in <a href="#/settings">Settings</a>.</Note>}
        <details><summary>Training settings</summary>
          <div className="grid">
            {field("epochs", "Epochs", "Passes over the training data", "any")}
            {field("learning_rate", "Learning rate", undefined, "any")}
            {field("batch_size", "Batch size", "Lower it if memory runs out")}
            {field("grad_accum", "Batches per update")}
            {field("max_length", "Longest example (tokens)", "Longer ones are cut")}
            {field("max_new_tokens", "Longest answer (tokens)")}
            {!parent && field("lora_r", "LoRA rank")}
            {!parent && field("lora_alpha", "LoRA alpha")}
            {method === "dpo" && field("dpo_beta", "Beta", "Higher stays closer to the starting version", "any")}
          </div>
          {check("load_in_4bit", "Load in 4-bit to save memory (NVIDIA only)")}
          {check("include_base", "Also test the original model, to see what training added")}
          {check("auto_judge", "Compare answers when training finishes")}
        </details>
        {where === "runpod" && gpu && (
          <Note title={`Up to ${money(price * hours)} of GPU time`}>
            {gpu.gpu.name} at {money(price)}/hour, for at most {hours} hours. It is shut down as soon as the job ends. Your training, preference and test data are sent to {gpu.cloud === "COMMUNITY" ? "a community-hosted machine" : "RunPod"}.
          </Note>)}
        <ErrorNote>{error}</ErrorNote>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !ready}>{where === "runpod" && gpu ? "Rent GPU and train" : "Start training"}</button></footer>
      </form>
    </Dialog>
  );
}

function ModelPicker({ value, onChange }: { value: Picked | null; onChange: (m: Picked) => void }) {
  const [from, setFrom] = useState<"hub" | "local">("hub");
  const [typed, setTyped] = useState("");
  const [query, setQuery] = useState("");
  const [size, setSize] = useState("9");
  const [folder, setFolder] = useState("");
  const { busy, error, act } = useAction();
  useEffect(() => { const t = setTimeout(() => setQuery(typed), 350); return () => clearTimeout(t); }, [typed]);
  const hub = useLoad<Model[]>(from === "hub" ? `/models/search?q=${encodeURIComponent(query)}${size ? `&max_params_b=${size}` : ""}` : null);
  const local = useLoad<{ folders: Model[]; cached: Model[] }>(from === "local" ? "/models/local" : null);
  const list = from === "hub" ? hub.data : local.data && [...local.data.folders, ...local.data.cached];
  return (
    <div className="model-picker">
      <Tabs label="Find models" value={from} onChange={setFrom} options={[["hub", "Hugging Face"], ["local", "On this computer"]]} />
      {from === "hub" ? (
        <div className="inline">
          <input type="search" aria-label="Search Hugging Face" placeholder="Search, for example Qwen or Llama" value={typed} onChange={(e) => setTyped(e.target.value)} />
          <select aria-label="Largest size" value={size} onChange={(e) => setSize(e.target.value)}><option value="1">Up to 1B</option><option value="4">Up to 4B</option><option value="9">Up to 9B</option><option value="35">Up to 35B</option><option value="">Any size</option></select>
        </div>
      ) : (
        <div className="inline">
          <input aria-label="Model folder" placeholder="/path/to/model" value={folder} onChange={(e) => setFolder(e.target.value)} />
          <button type="button" disabled={busy || !folder} onClick={() => act(async () => { onChange(await api("POST", "/models/folders", { path: folder })); setFolder(""); local.reload(); })}>Add folder</button>
        </div>
      )}
      <ErrorNote>{error ?? hub.error ?? local.error}</ErrorNote>
      <div className="choices" role="radiogroup" aria-label="Models">
        {!list && !hub.error && <p className="muted">Loading…</p>}
        {list?.length === 0 && <p className="muted">{from === "hub" ? "No models match." : "No models found in the Hugging Face cache. Add a folder with config.json and .safetensors files."}</p>}
        {list?.map((m) => (
          <label key={m.id} className={m.problem ? "off" : ""}>
            <input type="radio" name="model" disabled={!!m.problem} checked={value?.id === m.id} onChange={() => onChange(m)} />
            <span className="choice-name">{m.id}{m.problem && <span className="muted">{m.problem}</span>}{m.gated && <span className="muted">Needs approval and a Hugging Face token</span>}</span>
            <span className="muted tnum">{m.params ? compact(m.params) : ""}</span>
            <span className="muted tnum">{m.memory_gb && !m.problem ? `about ${Math.ceil(m.memory_gb)} GB` : ""}</span>
            <span className="muted">{m.license ?? ""}</span>
          </label>
        ))}
      </div>
      {value && <p>Selected: <b>{value.id}</b></p>}
    </div>
  );
}

function GpuPicker({ need, value, onChange }: { need: number | null; value: { gpu: Gpu; cloud: string } | null; onChange: (v: { gpu: Gpu; cloud: string }) => void }) {
  const { data, error } = useLoad<Gpu[]>("/compute/runpod/gpus");
  const [all, setAll] = useState(false);
  const [cloud, setCloud] = useState("SECURE");
  const rows = useMemo(() => (data ?? []).filter((g) => g.prices[cloud] && (all || !need || g.memory_gb >= need)).sort((a, b) => a.prices[cloud] - b.prices[cloud]), [data, all, cloud, need]);
  return (
    <>
      <div className="inline">
        <Tabs label="Type of host" value={cloud} onChange={setCloud} options={[["SECURE", "Data centre"], ["COMMUNITY", "Community, cheaper"]]} />
        {need && <label className="check"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} />Show GPUs under the estimated {Math.ceil(need)} GB</label>}
      </div>
      <ErrorNote>{error}</ErrorNote>
      <div className="choices" role="radiogroup" aria-label="GPUs">
        {!data && !error && <p className="muted">Loading…</p>}
        {data && !rows.length && <p className="muted">No GPU fits. Try the other host type or a smaller model.</p>}
        {rows.map((g) => (
          <label key={g.id} className={g.availability === "NONE" ? "off" : ""}>
            <input type="radio" name="gpu" disabled={g.availability === "NONE"} checked={value?.gpu.id === g.id && value.cloud === cloud} onChange={() => onChange({ gpu: g, cloud })} />
            <span className="choice-name">{g.name}</span><span className="muted tnum">{g.memory_gb} GB</span><span className="tnum">{money(g.prices[cloud])}/hour</span>
            <span className="muted">{{ NONE: "None free", LOW: "Few free", MEDIUM: "Some free", HIGH: "Many free" }[g.availability ?? ""] ?? ""}</span>
          </label>
        ))}
      </div>
    </>
  );
}
