import { useState } from "react";
import { active, api, pct, plural, useAction, useJob, useLoad, type Project, type Result, type Run } from "./api";
import { OutcomeBars, RangeChart } from "./charts";
import { Chat } from "./data";
import { ErrorNote, Note, Pager, Progress, stopJob, Tabs } from "./ui";

export function ResultsTab({ project, reload }: { project: Project; reload: () => void }) {
  const runs = project.runs.filter((r) => r.outputs > 0).reverse();
  const [picked, setPicked] = useState<string | null>(null);
  const run = runs.find((r) => r.id === picked) ?? runs[0];
  if (!run) return <div className="empty"><h2>No results yet</h2><p>Once a version finishes training, its answers to the test inputs are compared here with your reference answers.</p><a className="button" href={`#/p/${project.id}/train`}>Go to training</a></div>;
  const scored = runs.filter((r) => r.results.reference);
  const mixed = new Set(scored.map((r) => r.dataset_id)).size > 1;
  return (
    <div className="stack">
      {scored.length > 1 && (
        <section className="panel">
          <h3>Test inputs where the version matched or beat the reference</h3>
          <RangeChart selected={run.id} onSelect={setPicked} rows={scored.map((r) => ({ id: r.id, name: r.name, rate: r.results.reference!.rate, interval: r.results.reference!.interval, n: r.results.reference!.n }))} />
          <p className="muted">The bar is the likely range (95%) given how few inputs were tested. Versions whose bars overlap a lot may not really differ.</p>
          {mixed && <Note>These versions were tested on different datasets, so their scores aren't directly comparable.</Note>}
        </section>
      )}
      <RunResults key={run.id} run={run} project={project} reload={reload} picker={runs.length > 1 &&
        <select aria-label="Version" value={run.id} onChange={(e) => setPicked(e.target.value)}>{runs.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</select>} />
    </div>
  );
}

function RunResults({ run, reload, picker }: { run: Run; project: Project; reload: () => void; picker: React.ReactNode }) {
  const { busy, error, act } = useAction();
  const { events } = useJob(run.judge_job?.id);
  const job = run.judge_job;
  const { reference, base } = run.results;
  const misses = events.filter((e) => e.type === "warning").length;
  const judge = () => act(async () => { await api("POST", `/runs/${run.id}/judge`); reload(); });
  return (
    <>
      <section className="panel">
        <div className="head"><h2>{run.name}</h2>{picker}</div>
        {job && active(job) && <Progress job={job} onStop={() => stopJob(job)} />}
        <ErrorNote>{error ?? (job?.status === "failed" ? job.error : null)}</ErrorNote>
        {!active(job) && (!reference || job?.status !== "finished" || misses > 0) && (
          <div className="inline"><span>{!job ? "This version's answers haven't been compared yet." : misses ? `${plural(misses, "comparison")} failed.` : "The comparison didn't finish."}</span>
            <button className="primary" disabled={busy} onClick={judge}>{job ? "Continue comparing" : "Compare answers"}</button></div>
        )}
        <div className="headlines">
          {reference && <Headline r={reference} other="your reference answers" />}
          {base && <Headline r={base} other="the original model" />}
        </div>
        {reference && reference.n < 50 && <p className="muted">With {plural(reference.n, "test input")}, treat this as a direction, not a precise score.</p>}
      </section>
      {reference && reference.criteria.length > 0 && (
        <section className="panel"><h3>By criterion, against the reference</h3>
          <OutcomeBars other="Reference" rows={reference.criteria} /></section>
      )}
      <Answers run={run} />
    </>
  );
}

const Headline = ({ r, other }: { r: Result; other: string }) => (
  <div><b className="big tnum">{pct(r.rate)}</b><span>matched or beat {other}</span>
    <span className="muted">{r.tuned} better, {r.tie} tied, {r.opponent} worse. Likely range {pct(r.interval[0])} to {pct(r.interval[1])}.</span></div>
);

function Answers({ run }: { run: Run }) {
  const [opponent, setOpponent] = useState<"reference" | "base">("reference");
  const [winner, setWinner] = useState("");
  const [offset, setOffset] = useState(0);
  const result = run.results[opponent];
  const { data } = useLoad<{ total: number; rows: any[] }>(`/runs/${run.id}/answers?opponent=${opponent}&winner=${winner}&offset=${offset}&v=${result?.n ?? 0}`);
  const name = opponent === "reference" ? "Reference" : "Original model";
  const verdict: Record<string, string> = { tuned: "Your model was better", tie: "Tie", opponent: `${name} was better` };
  return (
    <section className="panel">
      <div className="head"><h3>Read the answers</h3>
        <div className="inline">
          <Tabs label="Compare with" value={opponent} onChange={(v) => { setOpponent(v); setOffset(0); }} options={[["reference", "Reference"], ["base", "Original model"]]} />
          <select aria-label="Outcome" value={winner} onChange={(e) => { setWinner(e.target.value); setOffset(0); }}>
            <option value="">All outcomes</option><option value="opponent">Your model was worse</option><option value="tie">Ties</option><option value="tuned">Your model was better</option></select>
        </div></div>
      {data?.rows.map((r) => (
        <article key={r.id} className="answer">
          <Chat prompt={r.prompt.filter((m: any) => m.role !== "system")} />
          <div className="pair">
            <div className="msg assistant"><b>Your model</b>{r.tuned || <em className="muted">Empty answer</em>}{!!r.cut_off && <span className="muted">Cut off at the length limit</span>}</div>
            <div className="msg"><b>{name}</b>{(opponent === "reference" ? r.response : r.base) ?? <em className="muted">Not tested</em>}</div>
          </div>
          {r.winner && <p><b>{verdict[r.winner]}.</b> {r.reason} <span className="muted">{Object.entries(r.scores).map(([k, s]: any) => `${k} ${s.tuned} vs ${s.opponent}`).join(", ")}</span></p>}
        </article>
      ))}
      {data?.total === 0 && <p className="muted">Nothing matches.</p>}
      {data && <Pager offset={offset} size={10} total={data.total} onChange={setOffset} />}
    </section>
  );
}
