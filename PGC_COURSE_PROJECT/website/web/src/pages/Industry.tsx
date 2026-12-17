// P4 (REQUIREMENTS.md D2): industry tools; every statement links to the official page it came from.
import { useEffect, useState } from "react";
import { ExternalLink } from "lucide-react";
import { getIndustry } from "../api";
import { Status, useTitle } from "../components";
import type { Industry as I } from "../types";

export default function Industry() {
  const [d, setD] = useState<I | null>(null);
  const [error, setError] = useState<string | null>(null);
  useTitle(d?.doc_title);
  useEffect(() => { getIndustry().then(setD).catch((e) => setError(String(e.message ?? e))); }, []);
  if (!d) return <main className="page"><Status error={error} loading={!error} /></main>;
  return (
    <main className="page">
      <div className="page-intro"><h1>{d.title}</h1><p>{d.intro}</p></div>
      <div className="tools">
        {d.tools.map((t) => (
          <section key={t.key} className="card tool" aria-labelledby={`t-${t.key}`}>
            <h2 id={`t-${t.key}`}>{t.name}</h2>
            <p>{t.what.text} <a href={t.what.url} target="_blank" rel="noreferrer" aria-label={`Source for ${t.name}`}><ExternalLink className="label-icon" aria-hidden="true" /></a></p>
            <dl className="facts">
              {t.rows.map((r) => (
                <div key={r.topic}>
                  <dt>{r.topic}</dt>
                  <dd>{r.text} {r.url && <a href={r.url} target="_blank" rel="noreferrer" aria-label={`Source: ${r.topic}`}><ExternalLink className="label-icon" aria-hidden="true" /></a>}</dd>
                </div>
              ))}
            </dl>
            <div className="ours"><strong>In our simulator</strong><p>{t.ours}</p></div>
          </section>
        ))}
      </div>
      <p className="muted">{d.checked}</p>
    </main>
  );
}
