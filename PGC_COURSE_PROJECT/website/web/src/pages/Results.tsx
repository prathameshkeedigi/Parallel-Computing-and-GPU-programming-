// P3 (REQUIREMENTS.md): measured lab results, Helios results and observations; numbers come from GET /api/results.
import { useEffect, useState } from "react";
import { getResults } from "../api";
import { Card, Status, useTitle } from "../components";
import type { Results as R } from "../types";

export default function Results() {
  const [r, setR] = useState<R | null>(null);
  const [error, setError] = useState<string | null>(null);
  useTitle("Results · GPU cluster scheduling simulator");
  useEffect(() => { getResults().then(setR).catch((e) => setError(String(e.message ?? e))); }, []);
  if (!r) return <main className="page"><Status error={error} loading={!error} /></main>;
  const lab = r.lab.cards.filter((c) => c.key !== "replay");
  const order = [...lab.filter((c) => c.key !== "fair_seeds"), ...lab.filter((c) => c.key === "fair_seeds")];   // per-seed table last, full width
  return (
    <main className="page">
      <div className="page-intro">
        <h1>Results and observations</h1>
        <p>{r.home.problem.text}</p>
      </div>
      <h2 className="section">Helios trace and the main findings</h2>
      <div className="pair">{r.home.cards.map((c) => <Card key={c.key} card={c} />)}</div>
      <h2 className="section">{r.lab.title}</h2>
      <p className="muted">{r.lab.intro}</p>
      <div className="pair">
        {order.map((c) => <div key={c.key} className={c.key === "fair_seeds" ? "span-all" : undefined}><Card card={c} /></div>)}
      </div>
    </main>
  );
}
