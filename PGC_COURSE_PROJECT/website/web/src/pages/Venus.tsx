// P2 (REQUIREMENTS.md 2a): replay one real Helios Venus day for one team queue. Scheduling happens only in the API (H4).
import { useEffect, useMemo, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { getVenusDays, venusReplay } from "../api";
import { Status, useTitle } from "../components";
import { viewAt } from "../sim";
import type { VenusDay, VenusOut } from "../types";

const POLICIES: [string, string][] = [["fifo", "FIFO"], ["sjf", "SJF"], ["backfill", "EASY backfill"],
  ["qssf", "QSSF"], ["pbf", "PBF (ours)"], ["befifo", "Kueue-style BestEffortFIFO"]];
const NAME = Object.fromEntries(POLICIES);
const HOUR = 3600;
const DAY = 24 * HOUR;
const SPEEDS = [5, 15, 60];                     // simulated minutes per real second
const hm = (s: number) => {
  const h = Math.floor(s / HOUR), m = Math.floor((s % HOUR) / 60);
  const two = (n: number) => String(n + 100).slice(1);   // zero-pad without a digit string
  return `${two(h)}:${two(m)}`;
};
const dur = (s: number) => { const h = (s / HOUR).toFixed(1), m = Math.round(s / 60); return s >= HOUR ? `${h} h` : `${m} min`; };

function Grid({ out, t }: { out: VenusOut; t: number }) {
  const v = useMemo(() => viewAt(out.records, t), [out, t]);
  const busy = Object.keys(v.gpuJob).length;
  return (
    <div className="venus-run">
      <div className="venus-run-head">
        <h3>{NAME[out.policy]}</h3>
        <span className="muted">{busy} / {out.n_gpus} GPUs busy</span>
      </div>
      <div className="vgrid" role="img" aria-label={`${busy} of ${out.n_gpus} GPUs busy`}>
        {Array.from({ length: out.n_gpus }, (_, g) => (
          <span key={g} className={v.gpuJob[g] ? "vgpu vgpu-busy" : "vgpu"} title={v.gpuJob[g] ? `GPU ${g}: job ${v.gpuJob[g]}` : `GPU ${g}: free`} />
        ))}
      </div>
      <dl className="counts">
        <div><dt>Waiting</dt><dd>{v.queue.length}</dd></div>
        <div><dt>Running</dt><dd>{v.running.length}</dd></div>
        <div><dt>Finished</dt><dd>{v.finished.length}</dd></div>
        <div><dt>Not arrived</dt><dd>{v.upcoming.length}</dd></div>
      </dl>
      <dl className="counts">
        <div><dt>Avg JCT (all jobs of the day)</dt><dd>{dur(out.means.jct)}</dd></div>
        <div><dt>Avg wait, simulated</dt><dd>{dur(out.means.wait)}</dd></div>
        <div><dt>Avg wait, real on Helios</dt><dd>{dur(out.means.real_wait)}</dd></div>
      </dl>
      {out.rejected.length > 0 && <p className="muted">Rejected (larger than this queue): {out.rejected.map((r) => r.id).join(", ")}</p>}
    </div>
  );
}

export default function Venus() {
  useTitle("Simulator · GPU cluster scheduling simulator");
  const [days, setDays] = useState<VenusDay[] | null>(null);
  const month = days?.length ? new Date(days[0].day).toLocaleString("en", { month: "long", year: "numeric", timeZone: "UTC" }) : "";
  const [day, setDay] = useState(""); const [vc, setVc] = useState("");
  const [a, setA] = useState("fifo"); const [b, setB] = useState("befifo");
  const [runs, setRuns] = useState<VenusOut[]>([]);
  const [t, setT] = useState(0); const [playing, setPlaying] = useState(false); const [speed, setSpeed] = useState(SPEEDS[1]);
  const [error, setError] = useState<string | null>(null); const [busy, setBusy] = useState(false);

  useEffect(() => {
    getVenusDays().then((d) => {
      setDays(d); setDay(d[0].day);
      const vcs = Object.entries(d[0].vcs).sort((x, y) => y[1] - x[1]); setVc(vcs[0][0]);
    }).catch((e) => setError(String(e.message ?? e)));
  }, []);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setT((x) => {
      const n = x + speed * 60 / 10;
      if (n >= DAY) { setPlaying(false); return DAY; }
      return n;
    }), 100);
    return () => clearInterval(id);
  }, [playing, speed]);

  const vcs = useMemo(() => Object.entries(days?.find((d) => d.day === day)?.vcs ?? {}).sort((x, y) => y[1] - x[1]), [days, day]);
  const run = () => {
    setBusy(true); setError(null); setPlaying(false); setT(0);
    Promise.all([a, b].filter((p, i) => i === 0 || p !== a).filter(Boolean).map((p) => venusReplay({ day, vc, policy: p })))
      .then((r) => { setRuns(r); setPlaying(true); })
      .catch((e) => setError(String(e.message ?? e)))
      .finally(() => setBusy(false));
  };
  if (!days) return <main className="page"><Status error={error} loading={!error} /></main>;

  return (
    <main className="page">
      <div className="page-intro">
        <h1>Simulator: replay a real day of the Helios Venus cluster</h1>
        <p>Venus is a GPU cluster at SenseTime. Its trace from {month} records every job: when it was submitted,
          how many GPUs it needed and how long it ran. Choose a day and one team queue, then two policies. Our
          simulator schedules the same real jobs under each policy, and you can watch the GPUs fill up.</p>
      </div>

      <section className="card">
        <div className="row">
          <label className="field">Day ({month})
            <select value={day} onChange={(e) => { setDay(e.target.value); const v = Object.entries(days.find((d) => d.day === e.target.value)!.vcs).sort((x, y) => y[1] - x[1]); setVc(v[0][0]); }}>
              {days.map((d) => <option key={d.day} value={d.day}>{d.day}</option>)}
            </select>
          </label>
          <label className="field">Team queue (jobs that day)
            <select value={vc} onChange={(e) => setVc(e.target.value)}>
              {vcs.map(([k, n]) => <option key={k} value={k}>{k} ({n} jobs)</option>)}
            </select>
          </label>
          <label className="field">Policy A
            <select value={a} onChange={(e) => setA(e.target.value)}>{POLICIES.map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select>
          </label>
          <label className="field">Policy B (compare)
            <select value={b} onChange={(e) => setB(e.target.value)}>
              <option value="">None</option>{POLICIES.map(([k, n]) => <option key={k} value={k}>{n}</option>)}
            </select>
          </label>
          <button className="btn btn-primary" onClick={run} disabled={busy || !vc}>Run the replay</button>
        </div>
        <Status error={error} loading={busy} />
      </section>

      {runs.length > 0 && (
        <section className="card">
          <div className="row player">
            <button className="btn" onClick={() => { if (t >= DAY) setT(0); setPlaying(!playing); }}>
              {playing ? <Pause className="btn-icon" aria-hidden="true" /> : <Play className="btn-icon" aria-hidden="true" />}{playing ? "Pause" : "Play"}
            </button>
            <button className="btn" onClick={() => { setPlaying(false); setT(0); }}><RotateCcw className="btn-icon" aria-hidden="true" />Reset</button>
            <label className="field">Speed
              <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                {SPEEDS.map((s) => <option key={s} value={s}>{s} min per second</option>)}
              </select>
            </label>
            <input className="timeline" type="range" min={0} max={DAY} step={60} value={t} aria-label="Time of day"
              onChange={(e) => { setPlaying(false); setT(Number(e.target.value)); }} />
            <span className="clock">{runs[0].day} {hm(t)}</span>
          </div>
          <div className="venus-runs">{runs.map((r) => <Grid key={r.policy} out={r} t={t} />)}</div>
        </section>
      )}

      <section className="card card-highlight">
        <h2>Read the numbers carefully</h2>
        <ul className="notes">
          <li>The replay starts at midnight with an empty cluster, so these numbers differ from the full-month results (E14).</li>
          <li>Each team queue is its own cluster: its GPU count is the team's quota on the first of September (as in E14). Jobs never move between queues.</li>
          <li>SJF, EASY backfill, QSSF and PBF use predicted run times here (median of the user's recent jobs), not the GBDT model of E14.</li>
          <li>The animation shows the first day. Averages cover every job submitted that day, including long jobs that end later.</li>
          <li>"Real on Helios" is the wait the trace recorded under Helios's own scheduler (Slurm).</li>
        </ul>
        <p className="muted">Want to type in your own jobs? Use the <a href="/sandbox">sandbox</a>.</p>
      </section>
    </main>
  );
}
