// P1 (REQUIREMENTS.md): one small job set scheduled by each policy, step by step (frames from the real simulator).
import { useEffect, useMemo, useState } from "react";
import { Pause, Play, RotateCcw, StepForward } from "lucide-react";
import { getSchedulers, getSetup, simulate } from "../api";
import { Card, Label, Status, useTitle } from "../components";
import { viewAt } from "../sim";
import type { Schedulers, Setup, SimOut } from "../types";
import { fmt } from "../format";

export default function Policies() {
  const [s, setS] = useState<Schedulers | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState(0); const [i, setI] = useState(0); const [playing, setPlaying] = useState(false);
  useTitle(s?.doc_title);
  const [setup, setSetup] = useState<Setup | null>(null);
  const [out, setOut] = useState<SimOut | null>(null);
  useEffect(() => {
    Promise.all([getSchedulers(), getSetup()]).then(([a, b]) => { setS(a); setSetup(b); }).catch((e) => setError(String(e.message ?? e)));
  }, []);
  const p = s?.tabs[tab];
  useEffect(() => {
    if (!p || !setup) return;
    setOut(null);
    simulate({ servers: 1, gpus_per_server: 4, policy: p.id, jobs: setup.example }).then(setOut).catch((e) => setError(String(e.message ?? e)));
  }, [p, setup]);
  const frames = p?.animation.times ?? [];
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setI((x) => { if (x + 1 >= frames.length) { setPlaying(false); return x; } return x + 1; }), 1200);
    return () => clearInterval(id);
  }, [playing, frames.length]);
  const now = Number(frames[i] ?? 0);
  const v = useMemo(() => (out ? viewAt(out.records, now) : null), [out, now]);
  const end = out ? Math.max(...out.records.map((r) => r.end)) : 1;
  if (!s || !p) return <main className="page"><Status error={error} loading={!error} /></main>;
  const pick = (k: number) => { setTab(k); setI(0); setPlaying(false); };

  return (
    <main className="page">
      <div className="page-intro">
        <h1>{s.title}</h1>
        <p>Every policy below schedules the same small set of jobs on the same GPUs. Pick a policy and press Play to
          see which job it starts next and why. Each picture is a real run of our simulator.</p>
      </div>
      <div className="policy-layout">
        <nav className="policy-tabs" aria-label="Policies">
          {s.tabs.map((t, k) => (
            <button key={t.id} className={k === tab ? "policy-tab active" : "policy-tab"} aria-pressed={k === tab} onClick={() => pick(k)}>
              <strong>{t.name}</strong><span>{t.rule}</span>
            </button>
          ))}
        </nav>
        <section className="card policy-view">
          <header className="card-head"><h2>{p.name}</h2><Label label={p.label} /></header>
          <p>{p.rule} <span className="muted">{p.runtime}</span></p>
          <div className="row">
            <button className="btn btn-primary" onClick={() => { if (i + 1 >= frames.length) setI(0); setPlaying(!playing); }}>
              {playing ? <Pause className="btn-icon" aria-hidden="true" /> : <Play className="btn-icon" aria-hidden="true" />}{playing ? "Pause" : "Play"}
            </button>
            <button className="btn" disabled={i + 1 >= frames.length} onClick={() => { setPlaying(false); setI(i + 1); }}><StepForward className="btn-icon" aria-hidden="true" />Step</button>
            <button className="btn" onClick={() => { setPlaying(false); setI(0); }}><RotateCcw className="btn-icon" aria-hidden="true" />Reset</button>
            <span className="muted">Step {i + 1} of {frames.length}</span>
          </div>
          <div className="anim">
            <div>
              <h3 className="clock">{(p.animation as unknown as { heads: string[] }).heads[i]}</h3>
              <ul className="events">{((p.animation.captions[i] ?? []) as unknown as string[]).map((c, k) => <li key={k}>{c}</li>)}</ul>
            </div>
            {v && out && (
              <div className="anim-state">
                <div className="gpu-quad">
                  {Array.from({ length: out.n_gpus }, (_, g) => (
                    <div key={g} className={v.gpuJob[g] ? "gpu-cell gpu-cell-busy" : "gpu-cell"}><span className="muted">GPU {g}</span><strong>{v.gpuJob[g] ?? "free"}</strong></div>
                  ))}
                </div>
                <p><strong>Waiting:</strong> {v.queue.map((r) => r.id).join(", ") || "none"}</p>
                <div className="gantt" aria-label="Timeline of each job">
                  {out.records.map((r) => (
                    <div key={r.id} className="gantt-row">
                      <span className="code">{r.id}</span>
                      <svg className="gantt-track" viewBox={[0, 0, end, 1].join(" ")} preserveAspectRatio="none" aria-hidden="true">
                        <rect className="gantt-wait" x={r.arrival} width={Math.max(0, Math.min(r.start, now) - r.arrival)} height={1} />
                        {now > r.start && <rect className="gantt-run" x={r.start} width={Math.min(r.end, now) - r.start} height={1} />}
                      </svg>
                      <span className="muted">{now >= r.end ? `JCT ${fmt(r.jct)} s` : ""}</span>
                    </div>
                  ))}
                  <div className="gantt-row"><span /><svg className="gantt-track gantt-now" viewBox={[0, 0, end, 1].join(" ")} preserveAspectRatio="none" aria-hidden="true"><rect className="gantt-line" x={now} width={end / 150} height={1} /></svg><span /></div>
                </div>
                <p className="muted">Light bar: waiting. Dark bar: running on its GPUs.</p>
              </div>
            )}
          </div>
        </section>
      </div>
      <div className="pair">
        <Card card={s.example} />
        {s.cards.map((c) => <Card key={c.key} card={c} />)}
      </div>
    </main>
  );
}
