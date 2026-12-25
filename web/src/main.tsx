import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { active, api, plural, useAction, useLoad, when, type Criterion, type Project, type ProjectInfo } from "./api";
import { DataTab } from "./data";
import { ResultsTab } from "./results";
import { SettingsPage } from "./settings";
import "./style.css";
import { TrainTab } from "./train";
import { Dialog, ErrorNote, Field } from "./ui";

const useHash = () => {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const update = () => setHash(location.hash);
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  return hash.replace(/^#\/?/, "").split("/");
};

function App() {
  const [page, id, tab] = useHash();
  return (
    <>
      <header className="top">
        <a className="brand" href="#/"><svg viewBox="0 0 26 16" aria-hidden><circle cx="8" cy="8" r="7" /><circle cx="21" cy="8" r="4" /></svg>Distillation Studio</a>
        <a href="#/settings" aria-current={page === "settings" ? "page" : undefined}>Settings</a>
      </header>
      <main>{page === "settings" ? <SettingsPage /> : page === "p" && id ? <ProjectPage key={id} id={id} tab={tab || "data"} /> : <Projects />}</main>
    </>
  );
}

function Projects() {
  const { data, error } = useLoad<(ProjectInfo & { datasets: number; runs: number })[]>("/projects");
  const [creating, setCreating] = useState(false);
  return (
    <>
      <div className="head"><h1>Projects</h1>{!!data?.length && <button className="primary" onClick={() => setCreating(true)}>New project</button>}</div>
      <ErrorNote>{error}</ErrorNote>
      {data?.length === 0 && (
        <div className="empty">
          <h2>Teach a small model one job</h2>
          <p>Bring examples of the work or have a large model write them, fine-tune a small model on them, and measure how close it gets.</p>
          <button className="primary" onClick={() => setCreating(true)}>New project</button>
        </div>
      )}
      <ul className="rows">
        {data?.map((p) => (
          <li key={p.id}><a href={`#/p/${p.id}`}><b>{p.name}</b><span className="muted">{p.task.slice(0, 140) || "No task description yet"}</span>
            <span className="muted">{plural(p.datasets, "dataset")} · {plural(p.runs, "version")} · {when(p.created)}</span></a></li>
        ))}
      </ul>
      {creating && <ProjectDialog onClose={() => setCreating(false)} onSaved={(p) => { location.hash = `#/p/${p.id}`; }} />}
    </>
  );
}

const START_RUBRIC: Criterion[] = [
  { name: "Correctness", description: "Factually right and consistent with the input" },
  { name: "Completeness", description: "Covers everything the input asks for" },
  { name: "Tone", description: "Fits the audience and situation" },
];

function ProjectDialog({ project, onClose, onSaved }: { project?: ProjectInfo; onClose: () => void; onSaved: (p: ProjectInfo) => void }) {
  const [form, setForm] = useState({
    name: project?.name ?? "", task: project?.task ?? "", system_prompt: project?.system_prompt ?? "", rubric: project?.rubric ?? START_RUBRIC,
  });
  const { busy, error, act } = useAction();
  const setRow = (i: number, change: Partial<Criterion>) => setForm({ ...form, rubric: form.rubric.map((r, k) => (k === i ? { ...r, ...change } : r)) });
  return (
    <Dialog title={project ? "Project settings" : "New project"} onClose={onClose}>
      <form onSubmit={(e) => { e.preventDefault(); act(async () => { onSaved(await api(project ? "PUT" : "POST", project ? `/projects/${project.id}` : "/projects", form)); onClose(); }); }}>
        <Field label="Name">{(id) => <input id={id} required autoFocus value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />}</Field>
        <Field label="What should the model do?" hint="Used when writing examples and when judging answers. Include rules an expert would know.">
          {(id) => <textarea id={id} rows={4} value={form.task} placeholder="Reply to customer support emails for an online shop. Refunds are allowed within 30 days…" onChange={(e) => setForm({ ...form, task: e.target.value })} />}
        </Field>
        <Field label="System prompt (optional)" hint="Added to every example, and needed again when you use the model.">
          {(id) => <textarea id={id} rows={2} value={form.system_prompt} onChange={(e) => setForm({ ...form, system_prompt: e.target.value })} />}
        </Field>
        <fieldset>
          <legend>What makes an answer good?</legend>
          {form.rubric.map((r, i) => (
            <div className="criterion" key={i}>
              <input aria-label={`Criterion ${i + 1}`} required value={r.name} onChange={(e) => setRow(i, { name: e.target.value })} />
              <input aria-label={`What ${r.name || "it"} means`} value={r.description} onChange={(e) => setRow(i, { description: e.target.value })} />
              <button type="button" className="quiet" aria-label={`Remove ${r.name}`} disabled={form.rubric.length === 1} onClick={() => setForm({ ...form, rubric: form.rubric.filter((_, k) => k !== i) })}>✕</button>
            </div>
          ))}
          {form.rubric.length < 8 && <button type="button" onClick={() => setForm({ ...form, rubric: [...form.rubric, { name: "", description: "" }] })}>Add criterion</button>}
        </fieldset>
        <ErrorNote>{error}</ErrorNote>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy}>{project ? "Save" : "Create project"}</button></footer>
      </form>
    </Dialog>
  );
}

type Step = { tab: string; name: string; state: "done" | "active" | "todo" | "bad"; detail: string };

/** Where the project stands, worked out from its data rather than stored. */
function steps(p: Project): Step[] {
  const sets = p.datasets;
  const run = p.runs.at(-1);
  const best = Math.max(0, ...sets.map((d) => d.counts.total));
  const split = sets.find((d) => d.counts.test);
  const step = (tab: string, name: string, done: boolean, busy: boolean, detail: string, bad = false): Step =>
    ({ tab, name, state: busy ? "active" : bad ? "bad" : done ? "done" : "todo", detail });
  const tuned = p.runs.filter((r) => r.method === "dpo").at(-1);
  return [
    step("data", "Collect data", best > 0, sets.some((d) => active(d.job)), best ? plural(best, "example") : "Import or generate"),
    step("data", "Split", !!split, false, split ? `${split.counts.train} / ${split.counts.preference} / ${split.counts.test}` : "Keep a test set aside"),
    step("train", "Train", p.runs.some((r) => r.has_model), p.runs.some((r) => active(r.train_job)), run ? plural(p.runs.length, "version") : "No versions yet", run?.train_job?.status === "failed"),
    step("results", "Compare", p.runs.some((r) => r.results.reference), p.runs.some((r) => active(r.judge_job)),
      run?.results.reference ? `${Math.round(run.results.reference.rate * 100)}% match or beat` : "Blind, against the reference", run?.judge_job?.status === "failed"),
    step("train", "Preference tune", !!tuned?.has_model, active(tuned?.train_job), tuned ? tuned.name : "Optional"),
  ];
}

function ProjectPage({ id, tab }: { id: string; tab: string }) {
  const { data: p, error, reload } = useLoad<Project>(`/projects/${id}`, (d) =>
    d.datasets.some((x) => active(x.job)) || d.runs.some((r) => active(r.train_job) || active(r.judge_job)) ? 2000 : false);
  const [editing, setEditing] = useState(false);
  if (!p) return error ? <ErrorNote>{error}</ErrorNote> : <p className="muted">Loading…</p>;
  return (
    <>
      <div className="head">
        <div><a className="muted" href="#/">Projects</a><h1>{p.name}</h1></div>
        <button onClick={() => setEditing(true)}>Project settings</button>
      </div>
      <ErrorNote>{error}</ErrorNote>
      <ol className="pipeline" aria-label="Pipeline">
        {steps(p).map((s) => (
          <li key={s.name} className={s.state}><a href={`#/p/${id}/${s.tab}`}>
            <i aria-hidden>{{ done: "✓", active: "", todo: "", bad: "!" }[s.state]}</i>
            <b>{s.name}</b><span>{s.detail}</span>
            <span className="sr">{{ done: "Done", active: "In progress", todo: "Not started", bad: "Needs attention" }[s.state]}</span></a></li>
        ))}
      </ol>
      <nav className="tabs page-tabs" aria-label="Project sections">
        {[["data", "Data"], ["train", "Train"], ["results", "Results"]].map(([key, text]) =>
          <a key={key} href={`#/p/${id}/${key}`} aria-current={tab === key ? "page" : undefined}>{text}</a>)}
      </nav>
      {tab === "train" ? <TrainTab project={p} reload={reload} /> : tab === "results" ? <ResultsTab project={p} reload={reload} /> : <DataTab project={p} reload={reload} />}
      {editing && <ProjectDialog project={p} onClose={() => setEditing(false)} onSaved={reload} />}
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
