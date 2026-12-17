// Reads the schedule returned by POST /api/simulate. No scheduling rule here (V5): only "where is each job at time t".
import type { JobRec } from "./types";

type Rec = Pick<JobRec, "id" | "arrival" | "start" | "end" | "gpus">;
export type View<T extends Rec = JobRec> = { upcoming: T[]; queue: T[]; running: T[]; finished: T[]; gpuJob: Record<number, string> };

export function viewAt<T extends Rec>(recs: T[], t: number): View<T> {
  const v: View<T> = { upcoming: [], queue: [], running: [], finished: [], gpuJob: {} };
  for (const r of recs) {
    if (r.arrival > t) v.upcoming.push(r);
    else if (r.start > t) v.queue.push(r);
    else if (r.end > t) { v.running.push(r); r.gpus.forEach((g) => { v.gpuJob[g] = r.id; }); }
    else v.finished.push(r);
  }
  return v;
}

export function eventTimes(recs: Rec[]): number[] {
  return [...new Set(recs.flatMap((r) => [r.arrival, r.start, r.end]))].sort((a, b) => a - b);
}

export function nextEvent(recs: Rec[], t: number): number | null {
  return eventTimes(recs).find((x) => x > t) ?? null;
}
