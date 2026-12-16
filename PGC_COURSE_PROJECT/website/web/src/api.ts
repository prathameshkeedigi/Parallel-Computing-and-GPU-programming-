import type { Results, Setup, SimIn, SimOut } from "./types";

async function check<T>(r: Response): Promise<T> {
  if (!r.ok) {
    const body = await r.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : r.statusText);
  }
  return r.json() as Promise<T>;
}

export const getSetup = () => fetch("/api/setup").then((r) => check<Setup>(r));
export const getResults = () => fetch("/api/results").then((r) => check<Results>(r));
export const simulate = (body: SimIn) =>
  fetch("/api/simulate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then((r) => check<SimOut>(r));
