import { useEffect, useState } from "react";
import { active, api, useAction, useLoad, type Llm, type Settings } from "./api";
import { ErrorNote, Field, Note, Progress, stopJob } from "./ui";

export function SettingsPage() {
  const { data: s, error, reload } = useLoad<Settings>("/settings", (d) => (active(d.setup_job) ? 1500 : false));
  const setup = useAction();
  if (!s) return error ? <ErrorNote>{error}</ErrorNote> : <p className="muted">Loading…</p>;
  const pc = s.computer;
  return (
    <div className="stack narrow">
      <h1>Settings</h1>
      <section className="panel">
        <h2>Large models</h2>
        <div className="grid">
          <LlmForm key={JSON.stringify(s.writer)} role="writer" title="Writes examples" value={s.writer} onSaved={reload} />
          <LlmForm key={"j" + JSON.stringify(s.judge)} role="judge" title="Judges answers" value={s.judge} onSaved={reload} />
        </div>
        {s.writer.model === s.judge.model && <Note title="Same model for both">A model may favour answers in its own style. For a fairer score, have a different model judge.</Note>}
      </section>
      <section className="panel">
        <h2>Keys</h2>
        <p className="muted">Kept in a private file on this computer. Environment variables take priority.</p>
        <Key name="anthropic" label="Anthropic" env="ANTHROPIC_API_KEY" source={s.secrets.anthropic} onSaved={reload} />
        <Key name="runpod" label="RunPod" env="RUNPOD_API_KEY" source={s.secrets.runpod} onSaved={reload} />
        <Key name="huggingface" label="Hugging Face" env="HF_TOKEN" source={s.secrets.huggingface} onSaved={reload} hint="Only for models that need approval. It is sent to the rented GPU so it can download them." />
        <Key name="openai_compatible" label="OpenAI-compatible server" env="OPENAI_API_KEY" source={s.secrets.openai_compatible} onSaved={reload} hint="Local servers such as Ollama don't need one." />
      </section>
      <section className="panel">
        <h2>Training on this computer</h2>
        <p>{pc.name}, {pc.memory_gb} GB{pc.device === "cuda" ? "" : " of memory"}. {pc.ready ? "Ready to train." : "The training libraries aren't installed."}</p>
        {active(s.setup_job) ? <Progress job={s.setup_job!} onStop={() => stopJob(s.setup_job!)} /> : (
          <>
            <ErrorNote>{setup.error ?? (s.setup_job?.status === "failed" ? <span className="pre">{s.setup_job.error}</span> : null)}</ErrorNote>
            {!pc.ready && <><button className="primary" disabled={setup.busy} onClick={() => setup.act(async () => { await api("POST", "/settings/setup"); reload(); })}>Install training libraries</button>
              <p className="muted">Several gigabytes on an NVIDIA machine. You don't need this to train on RunPod.</p></>}
          </>
        )}
      </section>
      <p className="muted">Distillation Studio {s.version}</p>
    </div>
  );
}

function Key({ name, label, env, source, hint, onSaved }: { name: string; label: string; env: string; source: string | null; hint?: string; onSaved: () => void }) {
  const [value, setValue] = useState("");
  const { busy, error, act } = useAction();
  const save = (v: string) => act(async () => { await api("PUT", `/settings/secrets/${name}`, { value: v }); setValue(""); onSaved(); });
  return (
    <form className="key" onSubmit={(e) => { e.preventDefault(); save(value); }}>
      <Field label={label} hint={hint}>{(id) => source === "environment" ? <p id={id}>Using {env} from your environment.</p> : (
        <div className="inline"><input id={id} type="password" autoComplete="off" value={value} placeholder={source ? "Saved. Enter a new key to replace it" : "Not set"} onChange={(e) => setValue(e.target.value)} />
          <button disabled={busy || !value}>Save</button>{source && <button type="button" className="quiet" disabled={busy} onClick={() => save("")}>Remove</button>}</div>)}</Field>
      <ErrorNote>{error}</ErrorNote>
    </form>
  );
}

const CLAUDE = [["claude-opus-5-6", "Claude Opus 5.6"], ["claude-sonnet-5-6", "Claude Sonnet 5.6"], ["claude-haiku-5-5", "Claude Haiku 5.5"]];

function LlmForm({ role, title, value, onSaved }: { role: string; title: string; value: Llm; onSaved: () => void }) {
  const [form, setForm] = useState(value);
  const { busy, error, act } = useAction();
  useEffect(() => setForm(value), [value]);
  const claude = form.provider === "anthropic";
  const changed = JSON.stringify(form) !== JSON.stringify(value);
  return (
    <form onSubmit={(e) => { e.preventDefault(); act(async () => { await api("PUT", `/settings/llm/${role}`, form); onSaved(); }); }}>
      <h3>{title}</h3>
      <Field label="Provider">{(id) => (
        <select id={id} value={form.provider} onChange={(e) => setForm(e.target.value === "anthropic" ? { provider: "anthropic", model: CLAUDE[0][0], base_url: "" } : { provider: "openai_compatible", model: "", base_url: "http://localhost:11434/v1" })}>
          <option value="anthropic">Anthropic</option><option value="openai_compatible">OpenAI-compatible (Ollama, vLLM, LM Studio)</option></select>)}</Field>
      {!claude && <Field label="Server address">{(id) => <input id={id} required value={form.base_url} onChange={(e) => setForm({ ...form, base_url: e.target.value })} />}</Field>}
      <Field label="Model">{(id) => claude ? (
        <select id={id} value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })}>
          {CLAUDE.map(([k, n]) => <option key={k} value={k}>{n}</option>)}{!CLAUDE.some(([k]) => k === form.model) && <option>{form.model}</option>}</select>
      ) : <input id={id} required placeholder="Name on the server" value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })} />}</Field>
      <ErrorNote>{error}</ErrorNote>
      <button disabled={busy || !changed}>Save</button>
    </form>
  );
}
