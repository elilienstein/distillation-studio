import { useEffect, useRef, useState, type ReactNode } from "react";
import { pct, type CriterionResult } from "./api";

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  useEffect(() => {
    const el = ref.current!;
    const watch = new ResizeObserver(() => setWidth(el.clientWidth));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  return [ref, width] as const;
}

function ticks(max: number, count = 4) {
  if (max <= 0) return [0, 1];
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
  return Array.from({ length: Math.ceil(max / step - 1e-9) + 1 }, (_, i) => +(i * step).toPrecision(6));
}

const Table = ({ head, rows }: { head: string[]; rows: ReactNode[][] }) => (
  <details className="as-table">
    <summary>Show as a table</summary>
    <div className="scroll"><table>
      <thead><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, k) => <td key={k} className="tnum">{c}</td>)}</tr>)}</tbody>
    </table></div>
  </details>
);

export type Series = { name: string; color: string; points: [number, number][]; dots?: boolean };

export function LineChart({ title, series, xMax, xLabel }: { title: string; series: Series[]; xMax: number; xLabel: string }) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState<number | null>(null);
  const shown = series.filter((s) => s.points.length);
  const H = 220, L = 44, R = 14, T = 10, B = 26;
  const ys = ticks(Math.max(0, ...shown.flatMap((s) => s.points.map((p) => p[1]))));
  const top = ys.at(-1)!;
  const right = Math.max(1, xMax);
  const x = (v: number) => L + (v / right) * (width - L - R);
  const y = (v: number) => T + (1 - v / top) * (H - T - B);
  const xs = [...new Set(shown.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => a - b);
  const move = (clientX: number) => {
    const at = ((clientX - ref.current!.getBoundingClientRect().left - L) / (width - L - R)) * right;
    if (xs.length) setHover(xs.reduce((a, b) => (Math.abs(b - at) < Math.abs(a - at) ? b : a)));
  };
  const at = (s: Series, step: number) => s.points.find((p) => p[0] === step)?.[1];
  return (
    <figure className="chart">
      <figcaption>{title}
        {shown.length > 1 && <span className="legend">{shown.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}</span>}
      </figcaption>
      <div ref={ref} className="plot" onPointerMove={(e) => move(e.clientX)} onPointerLeave={() => setHover(null)}>
        <svg width={width} height={H} role="img" aria-label={`${title}. ${shown.map((s) => `${s.name}: latest ${s.points.at(-1)![1].toFixed(3)}`).join(", ")}`}>
          {ys.map((t) => <g key={t}><line x1={L} x2={width - R} y1={y(t)} y2={y(t)} className="grid" /><text x={L - 8} y={y(t) + 4} textAnchor="end">{t}</text></g>)}
          {ticks(right).filter((t) => Number.isInteger(t) && x(t) < width - R - 40).map((t) => <text key={t} x={x(t)} y={H - 8} textAnchor="middle">{t}</text>)}
          <text x={width - R} y={H - 8} textAnchor="end" className="axis-name">{xLabel}</text>
          {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={T} y2={H - B} className="cross" />}
          {shown.map((s) => (
            <g key={s.name}>
              <polyline points={s.points.map((p) => `${x(p[0])},${y(p[1])}`).join(" ")} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
              {s.points.filter((p, i) => s.dots || p[0] === hover || i === s.points.length - 1).map((p) =>
                <circle key={p[0]} cx={x(p[0])} cy={y(p[1])} r={4} fill={s.color} className="ring" />)}
            </g>
          ))}
        </svg>
        {hover !== null && (
          <div className="tip" style={x(hover) > width / 2 ? { right: width - x(hover) + 10 } : { left: x(hover) + 10 }}>
            <b>{xLabel} {hover}</b>
            {shown.map((s) => at(s, hover) !== undefined && <div key={s.name}><i style={{ background: s.color }} />{s.name}<span className="tnum">{at(s, hover)!.toFixed(4)}</span></div>)}
          </div>
        )}
      </div>
      <Table head={[xLabel, ...shown.map((s) => s.name)]} rows={xs.map((v) => [v, ...shown.map((s) => at(s, v)?.toFixed(4) ?? "")])} />
    </figure>
  );
}

const OUTCOMES = [["tuned", "Your model better"], ["tie", "Tie"], ["opponent", "Other better"]] as const;

/** One row per criterion, split into better / tie / worse. */
export function OutcomeBars({ rows, other }: { rows: Pick<CriterionResult, "name" | "tuned" | "tie" | "opponent">[]; other: string }) {
  const names = { tuned: "Your model better", tie: "Tie", opponent: `${other} better` };
  return (
    <figure className="chart outcomes">
      <figcaption><span className="legend">{OUTCOMES.map(([k]) => <span key={k}><i className={k} />{names[k]}</span>)}</span></figcaption>
      {rows.map((r) => {
        const n = r.tuned + r.tie + r.opponent;
        return (
          <div className="outcome-row" key={r.name}>
            <span className="outcome-name">{r.name}</span>
            <div className="outcome-bar">
              {OUTCOMES.map(([k]) => r[k] > 0 && (
                <div key={k} className={k} style={{ flexGrow: r[k] }} tabIndex={0} aria-label={`${r.name}, ${names[k]}: ${r[k]} of ${n}`}>
                  {r[k] / n > 0.08 && <span className="tnum">{r[k]}</span>}
                  <div className="tip"><b>{r.name}</b><div>{names[k]}<span className="tnum">{r[k]} of {n} ({pct(r[k] / n)})</span></div></div>
                </div>
              ))}
            </div>
          </div>
        );
      })}
      <Table head={["Criterion", names.tuned, names.tie, names.opponent]} rows={rows.map((r) => [r.name, r.tuned, r.tie, r.opponent])} />
    </figure>
  );
}

/** Share of test prompts matched or beaten, with its likely range, one row per version. */
export function RangeChart({ rows, selected, onSelect }: {
  rows: { id: string; name: string; rate: number; interval: [number, number]; n: number }[]; selected?: string; onSelect: (id: string) => void;
}) {
  return (
    <figure className="chart ranges">
      {rows.map((r) => (
        <button key={r.id} className="range-row" aria-pressed={r.id === selected} onClick={() => onSelect(r.id)}
          aria-label={`${r.name}: ${pct(r.rate)}, likely range ${pct(r.interval[0])} to ${pct(r.interval[1])}`}>
          <span className="outcome-name">{r.name}</span>
          <span className="range-track">
            <span className="range-line" style={{ left: pct(r.interval[0]), width: `${(r.interval[1] - r.interval[0]) * 100}%` }} />
            <span className="range-dot" style={{ left: `${r.rate * 100}%` }} />
            <span className="tip"><b>{r.name}</b><span>{pct(r.interval[0])} to {pct(r.interval[1])} likely, {r.n} prompts</span></span>
          </span>
          <b className="tnum">{pct(r.rate)}</b>
        </button>
      ))}
      <div className="range-row axis" aria-hidden><span /><span className="range-ticks">{[0, 25, 50, 75, 100].map((t) => <span key={t} style={{ left: `${t}%` }}>{t}%</span>)}</span><span /></div>
    </figure>
  );
}
