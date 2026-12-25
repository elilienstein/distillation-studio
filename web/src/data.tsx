import { useState } from "react";
import { active, api, num, plural, useAction, useLoad, type Dataset, type Msg, type Project, type Settings } from "./api";
import { Dialog, ErrorNote, Field, Note, Pager, Progress, Status, stopJob, Tabs } from "./ui";

export function DataTab({ project, reload }: { project: Project; reload: () => void }) {
  const [adding, setAdding] = useState<"import" | "generate" | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const current = project.datasets.find((d) => d.id === picked) ?? project.datasets[0];
  const buttons = <div className="actions"><button className="primary" onClick={() => setAdding("import")}>Import a file</button><button className="primary" onClick={() => setAdding("generate")}>Generate examples</button></div>;
  const added = (d: Dataset) => { setAdding(null); setPicked(d.id); reload(); };
  return (
    <>
      {current ? (
        <>
          <div className="head"><h2>Datasets</h2>{buttons}</div>
          <div className="split">
            <ul className="picker">
              {project.datasets.map((d) => (
                <li key={d.id}><button aria-pressed={d.id === current.id} onClick={() => setPicked(d.id)}>
                  <b>{d.name}</b><span className="muted">{plural(d.counts.total, "example")}, {d.source}</span></button></li>
              ))}
            </ul>
            <DatasetView key={current.id} d={current} reload={reload} />
          </div>
        </>
      ) : (
        <div className="empty"><h2>Start with examples of the work</h2>
          <p>Each example is an input and the answer you would want. A few hundred good ones is a sensible start. You can also import inputs alone and have a large model answer them.</p>{buttons}</div>
      )}
      {adding === "import" && <ImportDialog project={project} onClose={() => setAdding(null)} onDone={added} />}
      {adding === "generate" && <GenerateDialog project={project} onClose={() => setAdding(null)} onDone={added} />}
    </>
  );
}

const SPLIT_TEXT = [
  ["train", "Training", "what the model learns from"],
  ["preference", "Preference", "checks progress, then feeds preference tuning"],
  ["test", "Test", "only ever used for scoring"],
] as const;

function DatasetView({ d, reload }: { d: Dataset; reload: () => void }) {
  const { busy, error, act } = useAction();
  const [shares, setShares] = useState({ preference: 20, test: 20 });
  const [filter, setFilter] = useState({ split: "", q: "", offset: 0 });
  const c = d.counts;
  const ready = c.total - c.missing;
  const isSplit = c.test > 0;
  const { data: page, reload: reloadRows } = useLoad<{ total: number; rows: any[] }>(
    `/datasets/${d.id}/examples?split=${filter.split}&q=${encodeURIComponent(filter.q)}&offset=${filter.offset}&v=${c.total}-${c.missing}-${c.test}`);
  const meta = d.meta;
  return (
    <div className="stack">
      <section className="panel">
        <div className="head"><h3>{d.name}</h3><a className="button" href={`/api/datasets/${d.id}/download`}>Download JSONL</a></div>
        {d.job && (active(d.job) ? <Progress job={d.job} onStop={() => stopJob(d.job!)} /> : d.job.status !== "finished" && <p><Status status={d.job.status} /> {plural(c.total, "example")} kept.</p>)}
        <ErrorNote>{d.job?.error}</ErrorNote>
        <p className="muted">
          {plural(c.total, "example")}
          {meta.skipped > 0 && ` · ${plural(meta.skipped, "unusable row")} left out`}
          {meta.duplicates > 0 && ` · ${plural(meta.duplicates, "exact duplicate")} removed`}
          {meta.failed_requests > 0 && ` · ${plural(meta.failed_requests, "request")} failed`}
          {meta.output_tokens > 0 && ` · written by ${meta.writer.join(", ")} using ${num(meta.input_tokens)} input and ${num(meta.output_tokens)} output tokens`}
        </p>
        {c.missing > 0 && !active(d.job) && (
          <div className="inline"><span>{plural(c.missing, "example")} {c.missing === 1 ? "has" : "have"} no response.</span>
            <button disabled={busy} onClick={() => act(async () => { await api("POST", `/datasets/${d.id}/answer`); reload(); })}>Have the large model answer them</button></div>
        )}
        <ErrorNote>{error}</ErrorNote>
      </section>
      <section className="panel">
        <h3>Split</h3>
        {isSplit && (
          <div className="split-bar">
            {SPLIT_TEXT.map(([key, name, what]) => c[key] > 0 && <div key={key} style={{ flexGrow: c[key] }}><i className={key} /><b className="tnum">{num(c[key])}</b> {name}<span className="muted">{what}</span></div>)}
          </div>
        )}
        {isSplit && c.unsplit > 0 && <Note>{plural(c.unsplit, "example")} arrived after the split and won't be used until you split again.</Note>}
        {d.runs > 0 ? <p className="muted">Locked, because {plural(d.runs, "version")} {d.runs === 1 ? "has" : "have"} been trained on it.</p> : (
          <form className="inline" onSubmit={(e) => { e.preventDefault(); act(async () => { await api("POST", `/datasets/${d.id}/split`, { preference: shares.preference / 100, test: shares.test / 100 }); reload(); }); }}>
            <label>Preference <input type="number" min={0} max={60} value={shares.preference} onChange={(e) => setShares({ ...shares, preference: +e.target.value })} /> %</label>
            <label>Test <input type="number" min={1} max={60} value={shares.test} onChange={(e) => setShares({ ...shares, test: +e.target.value })} /> %</label>
            <button className={isSplit ? "" : "primary"} disabled={busy || active(d.job) || ready < 10}>{isSplit ? "Split again" : "Split"}</button>
            <span className="muted">About {num(Math.round(ready * (100 - shares.preference - shares.test) / 100))} for training and {num(Math.round(ready * shares.test / 100))} for testing. Repeated inputs stay together.</span>
          </form>
        )}
      </section>
      <section className="panel">
        <div className="head"><h3>Examples</h3>
          <div className="inline">
            <input type="search" aria-label="Search examples" placeholder="Search" value={filter.q} onChange={(e) => setFilter({ ...filter, q: e.target.value, offset: 0 })} />
            {isSplit && <Tabs label="Show" value={filter.split} onChange={(split) => setFilter({ ...filter, split, offset: 0 })} options={[["", "All"], ["train", "Training"], ["preference", "Preference"], ["test", "Test"]]} />}
          </div></div>
        {page?.rows.map((r) => (
          <details className="example" key={r.id}>
            <summary><span>{r.prompt.at(-1).content}</span>{r.grp && <span className="muted">{r.grp}</span>}</summary>
            <Chat prompt={r.prompt} /><div className="msg assistant"><b>Response</b>{r.response ?? <em className="muted">None yet</em>}</div>
            {!d.runs && <button className="quiet" onClick={() => act(async () => { await api("DELETE", `/examples/${r.id}`); reload(); reloadRows(); })}>Delete example</button>}
          </details>
        ))}
        {page?.total === 0 && <p className="muted">Nothing matches.</p>}
        {page && <Pager offset={filter.offset} size={25} total={page.total} onChange={(offset) => setFilter({ ...filter, offset })} />}
      </section>
    </div>
  );
}

export const Chat = ({ prompt }: { prompt: Msg[] }) => (
  <>{prompt.map((m, i) => <div key={i} className={`msg ${m.role}`}><b>{{ system: "System", user: "Input", assistant: "Earlier reply" }[m.role]}</b>{m.content}</div>)}</>
);

type Preview = { upload_id: string; columns: string[]; count: number; rows: Record<string, string>[]; guess: Record<string, string | null> };

function ImportDialog({ project, onClose, onDone }: { project: Project; onClose: () => void; onDone: (d: Dataset) => void }) {
  const [preview, setPreview] = useState<Preview | null>(null);
  const [map, setMap] = useState<Record<string, string | null>>({});
  const [name, setName] = useState("");
  const { busy, error, act } = useAction();
  const load = (file?: File) => file && act(async () => {
    const form = new FormData();
    form.append("file", file);
    const p = await api<Preview>("POST", "/uploads", form);
    setPreview(p); setMap(p.guess); setName(file.name.replace(/\.\w+$/, ""));
  });
  const pick = (key: string, label: string, none: string, hint?: string) => (
    <Field label={label} hint={hint}>{(id) => (
      <select id={id} value={map[key] ?? ""} onChange={(e) => setMap({ ...map, [key]: e.target.value || null })}>
        <option value="">{none}</option>{preview!.columns.map((c) => <option key={c}>{c}</option>)}
      </select>)}</Field>
  );
  const chat = !!map.chat;
  return (
    <Dialog title="Import a file" onClose={onClose} wide={!!preview}>
      {!preview ? (
        <label className="drop" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); load(e.dataTransfer.files[0]); }}>
          <input type="file" accept=".csv,.tsv,.json,.jsonl,.ndjson" onChange={(e) => load(e.target.files?.[0])} />
          <b>{busy ? "Reading…" : "Choose a file or drop it here"}</b><span className="muted">CSV, TSV, JSON or JSONL. It stays on this computer until you train in the cloud or use a hosted model.</span>
        </label>
      ) : (
        <form onSubmit={(e) => { e.preventDefault(); act(async () => onDone(await api("POST", `/projects/${project.id}/datasets/import`, { name, upload_id: preview.upload_id, ...map }))); }}>
          <p>{plural(preview.count, "row")} found.</p>
          <div className="scroll"><table><thead><tr>{preview.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{preview.rows.map((r, i) => <tr key={i}>{preview.columns.map((c) => <td key={c}><div className="clip">{r[c]}</div></td>)}</tr>)}</tbody></table></div>
          <Field label="Dataset name">{(id) => <input id={id} required value={name} onChange={(e) => setName(e.target.value)} />}</Field>
          <div className="grid">
            {pick("chat", "Conversation column", "None, I have separate columns", "A list of messages. The last reply becomes the answer to learn.")}
            {!chat && pick("prompt", "Input column", "Choose a column")}
            {!chat && pick("response", "Response column", "None, a model will write them")}
            {pick("system", "System prompt column", project.system_prompt ? "None, use the project's" : "None")}
            {pick("group", "Category column", "None", "Keeps each category represented in every split.")}
          </div>
          <ErrorNote>{error}</ErrorNote>
          <footer><button type="button" onClick={() => setPreview(null)}>Choose another file</button><button className="primary" disabled={busy || (!map.chat && !map.prompt)}>Import</button></footer>
        </form>
      )}
      {!preview && <ErrorNote>{error}</ErrorNote>}
    </Dialog>
  );
}

const lines = (text: string) => text.split("\n").map((l) => l.trim()).filter(Boolean);

function GenerateDialog({ project, onClose, onDone }: { project: Project; onClose: () => void; onDone: (d: Dataset) => void }) {
  const [form, setForm] = useState({ name: "Generated examples", scenarios: "", styles: "", per_combo: 10 });
  const { data: settings } = useLoad<Settings>("/settings");
  const { busy, error, act } = useAction();
  const scenarios = lines(form.scenarios), styles = lines(form.styles);
  const combos = Math.max(1, scenarios.length) * Math.max(1, styles.length);
  const claude = settings?.writer.provider === "anthropic";
  return (
    <Dialog title="Generate examples" onClose={onClose}>
      <form onSubmit={(e) => { e.preventDefault(); act(async () => onDone(await api("POST", `/projects/${project.id}/datasets/generate`, { ...form, scenarios, styles }))); }}>
        {!project.task && <Note title="Add a task first">Describe what the model should do in Project settings. The writer works from that.</Note>}
        <Field label="Dataset name">{(id) => <input id={id} required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />}</Field>
        <Field label="Situations, one per line" hint="The cases you want covered, including the rare and difficult ones.">
          {(id) => <textarea id={id} rows={5} value={form.scenarios} placeholder={"Refund request inside 30 days\nParcel marked delivered but not received"} onChange={(e) => setForm({ ...form, scenarios: e.target.value })} />}</Field>
        <Field label="Who is writing, one per line (optional)">
          {(id) => <textarea id={id} rows={3} value={form.styles} placeholder={"Frustrated and brief\nPolite, gives too much detail"} onChange={(e) => setForm({ ...form, styles: e.target.value })} />}</Field>
        <Field label="Examples for each combination">{(id) => <input id={id} type="number" min={1} max={100} value={form.per_combo} onChange={(e) => setForm({ ...form, per_combo: +e.target.value })} />}</Field>
        <p><b className="tnum">{num(combos * form.per_combo)} examples</b> in {plural(combos * Math.ceil(form.per_combo / 5), "request")} to {settings?.writer.model ?? "…"}. <a href="#/settings">Change model</a></p>
        {claude && <Note title="Check this fits your client's use">Anthropic's terms restrict using Claude's output to build competing models. For other cases, an open model can write the examples instead.</Note>}
        <ErrorNote>{error}</ErrorNote>
        <footer><button type="button" onClick={onClose}>Cancel</button><button className="primary" disabled={busy || !project.task}>Generate</button></footer>
      </form>
    </Dialog>
  );
}

