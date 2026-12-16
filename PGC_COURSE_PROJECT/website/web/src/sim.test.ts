import { eventTimes, nextEvent, viewAt } from "./sim";
import out from "./fixtures/simulate_example.json";
import type { SimOut } from "./types";

const S = out as SimOut;

test("V4_view_at_time_splits_jobs_by_the_returned_schedule", () => {
  const t = S.records[0].start;
  const v = viewAt(S.records, t);
  for (const r of S.records) {
    const where = r.arrival > t ? v.upcoming : r.start > t ? v.queue : r.end > t ? v.running : v.finished;
    expect(where).toContain(r);
  }
  const busy = Object.keys(v.gpuJob).length;
  expect(busy).toBe(v.running.reduce((n, r) => n + r.gpus.length, 0));
});

test("V3_step_goes_to_the_next_arrival_start_or_end", () => {
  const ts = eventTimes(S.records);
  expect(ts).toEqual([...ts].sort((a, b) => a - b));
  expect(nextEvent(S.records, ts[0])).toBe(ts[1]);
  expect(nextEvent(S.records, ts[ts.length - 1])).toBeNull();
});
