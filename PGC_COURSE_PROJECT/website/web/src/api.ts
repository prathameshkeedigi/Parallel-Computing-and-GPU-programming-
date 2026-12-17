import type { Industry, Results, Schedulers, Setup, SimIn, SimOut, VenusDay, VenusOut } from "./types";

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
export const getSchedulers = () => fetch("/api/schedulers").then((r) => check<Schedulers>(r));
export const getIndustry = () => fetch("/api/industry").then((r) => check<Industry>(r));
export const getVenusDays = () => fetch("/api/venus/days").then((r) => check<VenusDay[]>(r));
export const venusReplay = (body: { day: string; vc: string; policy: string }) =>
  fetch("/api/venus/replay", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then((r) => check<VenusOut>(r));
