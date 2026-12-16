"""A2-A5, W2.4 (DESIGN_WEB 7): frames are built only from records and obey the physical rules."""
import pytest
from core import frames as F, loaders, sim_runner as S

POLS = ("fifo", "sjf", "backfill", "qssf", "pbf", "befifo")
STRICT = ("fifo", "sjf", "qssf")                       # no job may pass the head of the queue (F8)


def example(pol, online=True):
    return F.records_from_result(S.run_example(pol, online), S.example_jobs(), gpus_per_server=4)


def runs():
    """(name, policy, online, records) for every example run and every measured lab file."""
    out = [(f"ex-{p}-{o}", p, o, example(p, o)) for p in POLS for o in (True, False)]
    out += [(f"fair-{p}-{s}", p, True, F.records_from_sched(loaders.sched("fair", p, s)))
            for p in ("befifo", "qssf", "pbf") for s in range(1, 11)]
    out += [(f"first-{p}-{s}", p, not loaders.uses_exact("first", p), F.records_from_sched(loaders.sched("first", p, s)))
            for p in ("fifo", "sjf", "backfill", "pbf") for s in range(1, 4)]
    return out


RUNS = runs()
IDS = [r[0] for r in RUNS]


def test_A2_sched_rows_parse_gpus():
    r = F.records_from_sched(loaders.sched("fair", "pbf", 1))
    assert len(r) == 30 and all(isinstance(g, int) for x in r for g in x["gpus"])
    assert any(len(x["gpus"]) == 2 for x in r)


@pytest.mark.parametrize("name,pol,online,recs", RUNS, ids=IDS)
def test_A2_A4_bars_equal_records_at_every_event(name, pol, online, recs):
    times = F.event_times(recs)
    assert times == sorted({t for r in recs for t in (r["arrival"], r["start"], r["end"])})     # A4
    by = {r["id"]: r for r in recs}
    for t in times:
        for b in F.state(recs, t, pol, online)["bars"]:                                           # A2
            r = by[b["id"]]
            assert b["start"] == r["start"] and b["end"] == min(r["end"], t) and b["gpu"] in r["gpus"]
    final = F.state(recs, times[-1], pol, online)["bars"]
    assert sorted((b["id"], b["gpu"]) for b in final) == sorted((r["id"], g) for r in recs for g in r["gpus"])


@pytest.mark.parametrize("name,pol,online,recs", RUNS, ids=IDS)
def test_A5_physical_rules_in_every_frame(name, pol, online, recs):
    assert all(r["start"] >= r["arrival"] for r in recs)
    for t in F.event_times(recs):
        st = F.state(recs, t, pol, online)
        running = [r for r in recs if r["start"] <= t < r["end"]]
        assert sorted(g for r in running for g in r["gpus"]) == sorted(g for g, j in st["gpus"].items() if j)
        for r in running:                                  # gang: on all its GPUs in the same frame
            assert all(st["gpus"][g] == r["id"] for g in r["gpus"])


@pytest.mark.parametrize("name,pol,online,recs", [r for r in RUNS if r[1] in STRICT], ids=lambda x: str(x)[:20])
def test_A3_strict_policies_start_the_head_of_the_displayed_queue(name, pol, online, recs):
    for t in sorted({r["start"] for r in recs}):
        q = [r["id"] for r in F.queue_before(recs, t, pol, online)]
        starting = {r["id"] for r in recs if r["start"] == t}
        assert set(q[:len(starting)]) == starting, (t, q, starting)


def test_A3_queue_order_uses_the_policy_key():
    recs = example("pbf")                                  # GPU-time: D 3, B 4, C 6, A 8
    assert [r["id"] for r in F.queue_before(recs, 0, "pbf", True)] == ["D", "B", "C", "A"]
    assert [r["id"] for r in F.queue_before(recs, 0, "fifo", True)] == ["A", "B", "C", "D"]
    recs = example("sjf", False)                           # upper bound: true runtime, B 1, D 3, A 4, C 6
    assert [r["id"] for r in F.queue_before(recs, 0, "sjf", False)] == ["B", "D", "A", "C"]


def test_A3_measured_runs_carry_the_poll_lag():
    assert {r["lag"] for r in example("fifo")} == {0.0}
    assert {r["lag"] for r in F.records_from_sched(loaders.sched("fair", "qssf", 3))} == {F.POLL_S}
    assert loaders.uses_exact("first", "sjf") and not loaders.uses_exact("fair", "qssf")


def test_W2_4_compare_runs_share_one_clock():
    a, b = example("fifo"), example("pbf")
    assert F.event_times(a, b) == sorted(set(F.event_times(a)) | set(F.event_times(b)))
