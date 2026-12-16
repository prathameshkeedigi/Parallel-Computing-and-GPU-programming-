// Shared building blocks (DESIGN_WEB 12.3). Layout only: all words and numbers arrive from the API (S2).
import { useEffect, useRef } from "react";
import { NavLink } from "react-router-dom";
import { AlertTriangle, ArrowUpToLine, CircleCheck, Cpu, Database, FlaskConical, type LucideIcon } from "lucide-react";
import type { Card as CardT, Figure, Label as LabelT, Table as TableT } from "./types";

const ICONS: Record<string, LucideIcon> = {
  measured: Cpu, simulated: FlaskConical, helios: Database, upper_bound: ArrowUpToLine,
  not_fair: AlertTriangle, validation: CircleCheck,
};

/** D13: a label is words plus an icon, never colour alone. */
export function Label({ label }: { label: LabelT }) {
  const Icon = ICONS[label.id] ?? FlaskConical;
  return (
    <span className={`label label-${label.id.replace("_", "-")}`} data-testid="label">
      <Icon aria-hidden="true" className="label-icon" />
      {label.words}
    </span>
  );
}

/** D5: code columns (Job, Seed) in the code font; numbers right-aligned with tabular figures. */
export function DataTable({ table, caption }: { table: TableT; caption?: string }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        {caption && <caption>{caption}</caption>}
        <thead>
          <tr>{table.columns.map((c) => <th key={c.name} className={c.numeric ? "num" : undefined} scope="col">{c.name}</th>)}</tr>
        </thead>
        <tbody>
          {table.rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => {
                const c = table.columns[j];
                return <td key={j} className={[c.numeric && "num", c.code && "code"].filter(Boolean).join(" ") || undefined}>{cell}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A1: a figure built in Python, drawn by plotly.js (loaded only when a chart is shown). */
export function Chart({ figure, title }: { figure: Figure; title: string }) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = el.current;
    let gone = false;
    let purge: ((n: HTMLElement) => void) | null = null;
    import("plotly.js-dist-min").then(({ default: Plotly }) => {
      if (gone || !node) return;
      purge = Plotly.purge;
      Plotly.react(node, figure.data, figure.layout, { displayModeBar: false, responsive: true });
    });
    return () => { gone = true; if (node && purge) purge(node); };
  }, [figure]);
  return <div ref={el} className="chart" role="img" aria-label={title} />;
}

export function Card({ card }: { card: CardT }) {
  return (
    <section className={`card card-${card.kind}`} aria-labelledby={card.title ? `h-${card.key}` : undefined}>
      {(card.title || card.label) && (
        <header className="card-head">
          {card.title && <h2 id={`h-${card.key}`}>{card.title}</h2>}
          {card.label && <Label label={card.label} />}
        </header>
      )}
      {card.body.map((p, i) => (
        <p key={i}>{p.lead && <strong>{p.lead} </strong>}{p.text}</p>
      ))}
      {card.tables.map((t) => <DataTable key={t.key} table={t} />)}
      {card.chart && <Chart figure={card.chart} title={card.title ?? ""} />}
      {card.limits && <p className="limits">{card.limits}</p>}
    </section>
  );
}

/** D18: each page sets its own browser title. */
export function useTitle(title: string | undefined) {
  useEffect(() => {
    if (title) document.title = title;
  }, [title]);
}

export function Header({ site, links }: { site: string; links: { to: string; text: string }[] }) {
  return (
    <header className="site-head">
      <span className="site-name">{site}</span>
      <nav aria-label="Main">
        {links.map((l) => <NavLink key={l.to} to={l.to} end className="nav-link">{l.text}</NavLink>)}
      </nav>
    </header>
  );
}

export function Status({ error, loading }: { error: string | null; loading: boolean }) {
  if (error) return <p className="status status-error" role="alert"><AlertTriangle aria-hidden="true" className="label-icon" />{error}</p>;
  if (loading) return <div className="status status-loading" aria-busy="true" />;
  return null;
}
