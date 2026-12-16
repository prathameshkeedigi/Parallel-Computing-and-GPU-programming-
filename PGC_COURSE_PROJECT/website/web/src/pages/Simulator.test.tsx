import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import setup from "../fixtures/setup.json";
import out from "../fixtures/simulate_example.json";
import type { Setup, SimIn, SimOut } from "../types";

const api = vi.hoisted(() => ({ getSetup: vi.fn(), simulate: vi.fn(), getResults: vi.fn() }));
vi.mock("../api", () => api);
import Simulator from "./Simulator";

const ST = setup as unknown as Setup;
const W = ST.text.words;
const S = out as SimOut;

beforeEach(() => {
  api.getSetup.mockReset().mockResolvedValue(ST);
  api.simulate.mockReset().mockResolvedValue(S);
});

async function open() {
  render(<MemoryRouter><Simulator /></MemoryRouter>);
  await screen.findByRole("heading", { level: 1, name: ST.text.title });
}
const lastBody = () => api.simulate.mock.calls.at(-1)![0] as SimIn;
const clock = () => Number(screen.getByTestId("clock").dataset.t);

async function loadExample(times = 1) {
  fireEvent.click(screen.getByRole("button", { name: W.example }));
  await waitFor(() => expect(api.simulate).toHaveBeenCalledTimes(times));
  await screen.findByTestId("gpus");
}

test("V2_load_example_sends_the_example_jobs", async () => {
  await open();
  await loadExample();
  expect(lastBody().jobs).toEqual(ST.example);
});

test("V2_add_job_arrives_at_the_current_clock", async () => {
  await open();
  await loadExample();
  fireEvent.click(screen.getByRole("button", { name: W.step }));
  fireEvent.click(screen.getByRole("button", { name: W.step }));
  const t = clock();
  expect(t).toBeGreaterThan(0);
  fireEvent.change(screen.getByLabelText(W.user), { target: { value: "zoe" } });
  fireEvent.change(screen.getByLabelText(W.ngpu), { target: { value: "2" } });
  fireEvent.change(screen.getByLabelText(W.duration), { target: { value: "3" } });
  fireEvent.click(screen.getByRole("button", { name: W.add }));
  await waitFor(() => expect(api.simulate).toHaveBeenCalledTimes(2));
  const jobs = lastBody().jobs;
  expect(jobs.at(-1)).toMatchObject({ user: "zoe", ngpu: 2, duration: 3, arrival: t });
  expect(new Set(jobs.map((j) => j.id)).size).toBe(jobs.length);
  expect(clock()).toBe(t);                                              // clock kept after the re-run
});

test("V2_V1_changing_the_policy_reruns_the_same_jobs", async () => {
  await open();
  await loadExample();
  const pol = ST.policies[4];
  fireEvent.change(screen.getByLabelText(W.policy), { target: { value: pol.id } });
  await waitFor(() => expect(api.simulate).toHaveBeenCalledTimes(2));
  expect(lastBody()).toMatchObject({ policy: pol.id, jobs: ST.example });
  expect(screen.getByText(pol.rule)).toBeInTheDocument();
});

test("V3_step_play_pause_reset", async () => {
  await open();
  await loadExample();
  fireEvent.click(screen.getByRole("button", { name: W.step }));
  const t1 = clock();
  expect(t1).toBeGreaterThan(0);
  vi.useFakeTimers();
  fireEvent.click(screen.getByRole("button", { name: W.play }));
  await act(async () => { await vi.advanceTimersByTimeAsync(1500); });
  fireEvent.click(screen.getByRole("button", { name: W.pause }));
  const t2 = clock();
  expect(t2).toBeGreaterThan(t1);
  await act(async () => { await vi.advanceTimersByTimeAsync(1000); });
  expect(clock()).toBe(t2);                                             // paused: the clock holds
  vi.useRealTimers();
  fireEvent.click(screen.getByRole("button", { name: W.reset }));
  expect(clock()).toBe(0);
});

test("V4_gpu_grid_shows_running_jobs_and_means", async () => {
  await open();
  await loadExample();
  const grid = screen.getByTestId("gpus");
  expect(within(grid).getAllByTestId("gpu")).toHaveLength(S.n_gpus);
  S.records.filter((r) => r.start === 0).forEach((r) => expect(within(grid).getAllByText(r.id)).toHaveLength(r.gpus.length));
  expect(screen.getByText(W.mean_jct)).toBeInTheDocument();
});

test("V4_api_error_is_shown", async () => {
  api.simulate.mockRejectedValueOnce(new Error("bad input"));
  await open();
  fireEvent.click(screen.getByRole("button", { name: W.example }));
  expect(await screen.findByRole("alert")).toHaveTextContent("bad input");
});
