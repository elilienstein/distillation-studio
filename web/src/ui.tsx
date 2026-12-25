import { useEffect, useId, useRef, type ReactNode } from "react";
import { active, api, duration, num, type Job } from "./api";

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: (id: string) => ReactNode }) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {children(id)}
      {hint && <p className="hint">{hint}</p>}
    </div>
  );
}

export const ErrorNote = ({ children }: { children: ReactNode }) =>
  children ? <div className="note bad" role="alert"><b>Problem</b><span>{children}</span></div> : null;
export const Note = ({ title, children }: { title?: string; children: ReactNode }) =>
  <div className="note">{title && <b>{title}</b>}<span>{children}</span></div>;

const STATUS: Record<string, [string, string]> = {
  running: ["●", "Running"], queued: ["●", "Waiting"], finished: ["✓", "Done"], failed: ["✕", "Failed"],
  cancelled: ["–", "Stopped"], interrupted: ["!", "Interrupted"],
};
export function Status({ status }: { status: string }) {
  const [icon, label] = STATUS[status] ?? ["", status];
  return <span className={`status ${status}`}><i aria-hidden>{icon}</i>{label}</span>;
}

export function Progress({ job, onStop }: { job: Job; onStop?: () => void }) {
  const known = job.total > 0;
  const share = known ? Math.min(1, job.done / job.total) : 0;
  const ends = job.finished ?? Date.now() / 1000;
  return (
    <div className="progress">
      <div className="progress-line">
        <span>{job.stage || "Starting"}</span>
        <span className="muted tnum">
          {known && job.stage !== "Uploading" && `${num(job.done)} of ${num(job.total)} · `}{duration(ends - job.started)}
        </span>
        {onStop && active(job) && <button type="button" className="quiet" onClick={onStop}>Stop</button>}
      </div>
      <div className="bar" role="progressbar" aria-label={job.stage} aria-valuemin={0} aria-valuemax={100}
        aria-valuenow={known ? Math.round(share * 100) : undefined}>
        <div className={known ? "" : "unknown"} style={known ? { width: `${share * 100}%` } : undefined} />
      </div>
    </div>
  );
}

export const stopJob = (job: Job) => api("POST", `/jobs/${job.id}/cancel`);

export function Dialog({ title, children, onClose, wide }: { title: string; children: ReactNode; onClose: () => void; wide?: boolean }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  return (
    <dialog ref={ref} className={wide ? "wide" : ""} aria-label={title} onCancel={(e) => { e.preventDefault(); onClose(); }}>
      <header><h2>{title}</h2><button type="button" className="quiet" onClick={onClose} aria-label="Close">✕</button></header>
      {children}
    </dialog>
  );
}

export function Tabs<T extends string>({ value, options, onChange, label }: {
  value: T; options: [T, string][]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div className="tabs" role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button type="button" key={key} aria-pressed={key === value} onClick={() => onChange(key)}>{text}</button>
      ))}
    </div>
  );
}

export function Pager({ offset, size, total, onChange }: { offset: number; size: number; total: number; onChange: (o: number) => void }) {
  if (total <= size) return null;
  return (
    <div className="pager">
      <button type="button" disabled={!offset} onClick={() => onChange(Math.max(0, offset - size))}>Previous</button>
      <span className="muted tnum">{num(offset + 1)}–{num(Math.min(total, offset + size))} of {num(total)}</span>
      <button type="button" disabled={offset + size >= total} onClick={() => onChange(offset + size)}>Next</button>
    </div>
  );
}
