// v3 Simulator page (REQUIREMENTS_WEB 5b, V1-V4). Words from GET /api/setup; schedule from POST /api/simulate.
import { useCallback, useEffect, useMemo, useState } from "react";
import { Eraser, ListPlus, Pause, Play, Plus, RotateCcw, StepForward } from "lucide-react";
import { getSetup, simulate } from "../api";
import { DataTable, Header, Label, Status, useTitle } from "../components";
import { fmt } from "../format";
import { eventTimes, nextEvent, viewAt } from "../sim";
import type { JobIn, JobRec, Setup, SimOut, Table } from "../types";

const TICK_MS = 100;
const SPEEDS = [1, 5, 25, 100];
type Cfg = { servers: number; gpus_per_server: number; policy: string };

export default function Simulator() {
  const [setup, setSetup] = useState<Setup | null>(null);
  const [cfg, setCfg] = useState<Cfg>({ servers: 1, gpus_per_server: 4, policy: "fifo" });
  const [jobs, setJobs] = useState<JobIn[]>([]);
  const [run, setRun] = useState<{ out: SimOut; cfg: Cfg } | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(SPEEDS[0]);
  const [form, setForm] = useState({ user: "", ngpu: 1, duration: 5 });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { getSetup().then(setSetup, (e: Error) => setError(e.message)); }, []);
  useTitle(setup?.text.doc_title);

  const rerun = useCallback(async (nextJobs: JobIn[], nextCfg: Cfg) => {
    setBusy(true);
    try {
      const out = await simulate({ ...nextCfg, jobs: nextJobs });
      setJobs(nextJobs); setRun({ out, cfg: nextCfg }); setError(null);
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    } finally { setBusy(false); }
  }, []);

  const recs = run?.out.records ?? [];
  const last = useMemo(() => { const ts = eventTimes(recs); return ts.length ? ts[ts.length - 1] : 0; }, [recs]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setT((x) => {
        const y = x + (speed * TICK_MS) / 1000;
        if (y >= last) { setPlaying(false); return last; }
        return y;
      });
    }, TICK_MS);
    return () => clearInterval(id);
  }, [playing, speed, last]);

  if (!setup) return <main className="page"><Status error={error} loading={!error} /></main>;
  const W = setup.text.words;
  const L = setup.limits;
  const policy = setup.policies.find((p) => p.id === cfg.policy)!;
  const v = viewAt(recs, t);
  const next = nextEvent(recs, t);

  const changeCfg = (patch: Partial<Cfg>) => {
    const c = { ...cfg, ...patch };
    setCfg(c);
    if (jobs.length) rerun(jobs, c);
  };
  const newId = () => {
    const ids = new Set(jobs.map((j) => j.id));
    let n = jobs.length + 1;
    while (ids.has(`J${n}`)) n += 1;
    return `J${n}`;
  };
  const addJob = async (e: React.FormEvent) => {
    e.preventDefault();
    const job: JobIn = { id: newId(), user: form.user.trim() || W.user.toLowerCase(), arrival: t, ngpu: form.ngpu, duration: form.duration };
    await rerun([...jobs, job], cfg);
  };
  const loadExample = async () => {
    setPlaying(false);
    if (await rerun(setup.example, cfg)) setT(0);
  };
  const clear = () => { setPlaying(false); setJobs([]); setRun(null); setT(0); setError(null); };

  const n = (x: number) => fmt(x);
  const table = (key: string, cols: [string, boolean, boolean][], rows: string[][]): Table =>
    ({ key, columns: cols.map(([name, numeric, code]) => ({ name, numeric, code })), rows });
  const job: [string, boolean, boolean] = [W.col_job, false, true];
  const user: [string, boolean, boolean] = [W.col_user, false, false];
  const gpus: [string, boolean, boolean] = [W.col_gpus, true, false];
  const pd = (r: JobRec) => [n(r.pred), n(r.dur)];
  const lists: { title: string; t: Table }[] = [
    { title: W.queue, t: table("queue", [job, user, gpus, [W.col_arrival, true, false], [W.col_pred, true, false], [W.col_dur, true, false]],
        v.queue.map((r) => [r.id, r.user, String(r.ngpu), n(r.arrival), ...pd(r)])) },
    { title: W.running, t: table("running", [job, user, [W.col_gpu_ids, false, true], [W.col_start, true, false], [W.col_end, true, false]],
        v.running.map((r) => [r.id, r.user, r.gpus.join(", "), n(r.start), n(r.end)])) },
    { title: W.finished, t: table("finished", [job, user, gpus, [W.col_wait, true, false], [W.col_jct, true, false], [W.col_pred, true, false], [W.col_dur, true, false]],
        v.finished.map((r) => [r.id, r.user, String(r.ngpu), n(r.wait), n(r.jct), ...pd(r)])) },
    { title: W.upcoming, t: table("upcoming", [job, user, gpus, [W.col_arrival, true, false]],
        v.upcoming.map((r) => [r.id, r.user, String(r.ngpu), n(r.arrival)])) },
  ];
  const rejected = run?.out.rejected ?? [];
  const G = run?.cfg.gpus_per_server ?? cfg.gpus_per_server;
  const servers = run ? Array.from({ length: run.cfg.servers }, (_, s) => s) : [];

  return (
    <>
      <Header site={setup.text.site} links={setup.text.nav} />
      <main className="page">
        <div className="page-intro">
          <div className="card-head"><h1>{setup.text.title}</h1><Label label={setup.text.label} /></div>
          <p>{setup.text.intro}</p>
        </div>

        <div className="pair">
          <section className="card" aria-labelledby="h-setup">
            <h2 id="h-setup">{W.setup}</h2>
            <div className="row">
              <label className="field field-narrow">{W.servers}
                <input type="number" min={1} max={L.servers} value={cfg.servers}
                  onChange={(e) => changeCfg({ servers: Number(e.target.value) })} /></label>
              <label className="field field-narrow">{W.gpus_per_server}
                <input type="number" min={1} max={L.gpus_per_server} value={cfg.gpus_per_server}
                  onChange={(e) => changeCfg({ gpus_per_server: Number(e.target.value) })} /></label>
              <label className="field">{W.policy}
                <select value={cfg.policy} onChange={(e) => changeCfg({ policy: e.target.value })}>
                  {setup.policies.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
                </select></label>
            </div>
            <p className="rule">{policy.rule}</p>
            <p className="limits">{W.pred_note}</p>
          </section>

          <section className="card" aria-labelledby="h-jobs">
            <h2 id="h-jobs">{W.jobs}</h2>
            <form className="row" onSubmit={addJob}>
              <label className="field">{W.user}
                <input value={form.user} maxLength={L.user_chars} onChange={(e) => setForm({ ...form, user: e.target.value })} /></label>
              <label className="field field-narrow">{W.ngpu}
                <input type="number" min={1} max={L.job_gpus} value={form.ngpu}
                  onChange={(e) => setForm({ ...form, ngpu: Number(e.target.value) })} /></label>
              <label className="field field-narrow">{W.duration}
                <input type="number" min={1} max={L.duration_s} step="any" value={form.duration}
                  onChange={(e) => setForm({ ...form, duration: Number(e.target.value) })} /></label>
              <button className="btn btn-primary" type="submit" disabled={busy}><Plus aria-hidden="true" className="btn-icon" />{W.add}</button>
            </form>
            <p className="limits">{W.add_note}</p>
            <div className="row">
              <button className="btn" type="button" onClick={loadExample} disabled={busy}><ListPlus aria-hidden="true" className="btn-icon" />{W.example}</button>
              <button className="btn" type="button" onClick={clear} disabled={busy || !jobs.length}><Eraser aria-hidden="true" className="btn-icon" />{W.clear}</button>
            </div>
          </section>
        </div>

        <Status error={error} loading={false} />

        {!run ? <p className="empty">{W.empty}</p> : (
          <>
            <section className="card" aria-labelledby="h-cluster">
              <div className="card-head">
                <h2 id="h-cluster">{W.cluster}</h2>
                <span className="clock" data-testid="clock" data-t={t}>{W.clock}: {n(t)} {W.unit}</span>
              </div>
              <div className="row">
                <button className="btn btn-primary" type="button" onClick={() => setPlaying(!playing)} disabled={!playing && next === null}>
                  {playing ? <Pause aria-hidden="true" className="btn-icon" /> : <Play aria-hidden="true" className="btn-icon" />}{playing ? W.pause : W.play}
                </button>
                <button className="btn" type="button" onClick={() => { setPlaying(false); if (next !== null) setT(next); }} disabled={next === null}>
                  <StepForward aria-hidden="true" className="btn-icon" />{W.step}</button>
                <button className="btn" type="button" onClick={() => { setPlaying(false); setT(0); }}>
                  <RotateCcw aria-hidden="true" className="btn-icon" />{W.reset}</button>
                <label className="field">{W.speed}
                  <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                    {SPEEDS.map((s) => <option key={s} value={s}>{s}{W.speed_unit}</option>)}
                  </select></label>
              </div>
              <div className="servers" data-testid="gpus">
                {servers.map((s) => (
                  <div key={s}>
                    <div className="server-name">{W.server} {s + 1}</div>
                    <div className="gpus">
                      {Array.from({ length: G }, (_, k) => s * G + k).map((g) => (
                        <div key={g} data-testid="gpu" className={v.gpuJob[g] ? "gpu gpu-busy" : "gpu"}>
                          <span className="gpu-id">{W.gpu} {g}</span>
                          <span className={v.gpuJob[g] ? "gpu-job" : "empty"}>{v.gpuJob[g] ?? W.idle}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
              <div className="metrics">
                <div className="metric"><span className="metric-value">{n(run.out.means.jct)}</span><span className="metric-name">{W.mean_jct}</span></div>
                <div className="metric"><span className="metric-value">{n(run.out.means.wait)}</span><span className="metric-name">{W.mean_wait}</span></div>
              </div>
            </section>

            <div className="stack">
              {lists.map((x) => (
                <section key={x.t.key} className="card">
                  <h3>{x.title}</h3>
                  {x.t.rows.length ? <DataTable table={x.t} /> : <p className="empty">{W.none}</p>}
                </section>
              ))}
              {rejected.length > 0 && (
                <section className="card">
                  <h3>{W.rejected}</h3>
                  <DataTable table={table("rejected", [job, [W.col_reason, false, false]], rejected.map((r) => [r.id, r.reason]))} />
                </section>
              )}
            </div>
          </>
        )}
      </main>
    </>
  );
}
