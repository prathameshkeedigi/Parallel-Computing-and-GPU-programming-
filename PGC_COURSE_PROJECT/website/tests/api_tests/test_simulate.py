"""v3 interactive simulator: REQUIREMENTS_WEB section 5b (V1-V9)."""
import random

import pytest
from fastapi.testclient import TestClient

from api.main import app
from core import sim_runner
from core.paths import Job, simulate
from core.policies import POLICIES

C = TestClient(app)
SIX = ("fifo", "sjf", "backfill", "qssf", "pbf", "befifo")


def body(jobs, policy="fifo", servers=1, gpus=4):
    return {"servers": servers, "gpus_per_server": gpus, "policy": policy, "jobs": jobs}


def job(i, arrival, ngpu, duration, user="u1"):
    return {"id": f"J{i}", "user": user, "arrival": arrival, "ngpu": ngpu, "duration": duration}


def run(b):
    r = C.post("/api/simulate", json=b)
    assert r.status_code == 200, r.text
    return r.json()


def random_jobs(rng, n, max_gpu=4):
    t, out = 0.0, []
    for i in range(n):
        t += rng.choice([0, 0, 1, 2, 3.5])
        out.append(job(i, t, rng.randint(1, max_gpu), rng.choice([1, 2, 3, 5, 8]), rng.choice(["a", "b", "c"])))
    return out


def test_V1_setup_lists_six_policies_with_rules_and_limits():
    s = C.get("/api/setup").json()
    assert [p["id"] for p in s["policies"]] == list(SIX)
    assert all(p["name"] == POLICIES[p["id"]].name and p["rule"] == POLICIES[p["id"]].rule for p in s["policies"])
    assert s["limits"]["jobs"] == 50 and s["limits"]["servers"] == 4 and s["limits"]["gpus_per_server"] == 8
    assert [j["id"] for j in s["example"]] == [j.id for j in sim_runner.example_jobs()]


def test_V4_records_carry_view_fields_and_means():
    out = run(body([job(1, 0, 2, 4), job(2, 0, 4, 1), job(3, 0, 1, 2, "new_user")], "sjf"))
    assert out["n_gpus"] == 4
    r = {x["id"]: x for x in out["records"]}
    for x in r.values():
        assert set(x) >= {"id", "user", "arrival", "start", "end", "ngpu", "gpus", "pred", "dur", "wait", "jct"}
        assert x["wait"] == pytest.approx(x["start"] - x["arrival"]) and x["jct"] == pytest.approx(x["end"] - x["arrival"])
    from gpusim import Predictor                                           # R18 fallback for a new user (V4)
    assert r["J3"]["pred"] == Predictor(sim_runner.example_history(), sim_runner.EXAMPLE["pred_default"]).predict("new_user", 1)
    n = len(out["records"])
    assert out["means"]["jct"] == pytest.approx(sum(x["jct"] for x in r.values()) / n)
    assert out["means"]["wait"] == pytest.approx(sum(x["wait"] for x in r.values()) / n)


def test_V4_rejected_jobs_listed_with_reason():
    out = run(body([job(1, 0, 3, 2), job(2, 0, 6, 2)], servers=2, gpus=4))   # 6 GPUs: not one server, not whole servers
    assert [x["id"] for x in out["records"]] == ["J1"]
    assert [x["id"] for x in out["rejected"]] == ["J2"] and out["rejected"][0]["reason"]


@pytest.mark.parametrize("policy", SIX)
def test_V7_api_equals_direct_simulator_run(policy):
    rng = random.Random(7)
    jobs = random_jobs(rng, 12)
    out = run(body(jobs, policy, servers=2, gpus=4))
    js = [Job(j["id"], j["arrival"], j["ngpu"], j["duration"], user=j["user"]) for j in jobs]
    ex = sim_runner.EXAMPLE
    res = simulate(js, servers=2, gpus_per_server=4, policy=policy, history=sim_runner.example_history(),
                   online=True, startup_s=ex["startup_s"], pred_default=ex["pred_default"])
    for x in out["records"]:
        assert (x["start"], x["end"]) == (res.jobs[x["id"]].start, res.jobs[x["id"]].end)


@pytest.mark.parametrize("policy", SIX)
def test_V6_adding_a_job_never_changes_the_past(policy):
    rng = random.Random(hash(policy) % 1000)
    for case in range(25):
        jobs = random_jobs(rng, rng.randint(2, 10))
        servers, gpus = rng.choice([(1, 2), (1, 4), (2, 4)])
        before = {x["id"]: x for x in run(body(jobs, policy, servers, gpus))["records"]}
        t = rng.choice([x["start"] for x in before.values()] + [jobs[-1]["arrival"] + 1.5])
        new = job(99, t, rng.randint(1, gpus), rng.choice([1, 4, 9]), rng.choice(["a", "z"]))
        after = {x["id"]: x for x in run(body(jobs + [new], policy, servers, gpus))["records"]}
        for i, x in before.items():
            if x["start"] < t:
                assert (after[i]["start"], after[i]["end"]) == (x["start"], x["end"]), (policy, case, i, t)


@pytest.mark.parametrize("bad", [
    {"servers": 5}, {"servers": 0}, {"gpus_per_server": 9}, {"policy": "random"},
    {"jobs": [job(i, 0, 1, 1) for i in range(51)]},
    {"jobs": [job(1, 0, 1, 0)]}, {"jobs": [job(1, 0, 1, 3601)]}, {"jobs": [job(1, -1, 1, 1)]},
    {"jobs": [job(1, 0, 0, 1)]}, {"jobs": [job(1, 0, 33, 1)]}, {"jobs": [job(1, 0, 1, 1, "u" * 21)]},
    {"jobs": [job(1, 0, 1, 1), job(1, 1, 1, 1)]},                                         # duplicate id
])
def test_V8_bad_input_is_refused_with_422(bad):
    b = body([job(1, 0, 1, 1)])
    b.update(bad)
    r = C.post("/api/simulate", json=b)
    assert r.status_code == 422, r.text


def test_V8_slow_run_is_stopped(monkeypatch):
    import time
    from api import main
    monkeypatch.setattr(main, "SIM_TIMEOUT_S", 0.2)
    monkeypatch.setattr(sim_runner, "run_custom", lambda *a, **k: time.sleep(1))
    assert C.post("/api/simulate", json=body([job(1, 0, 1, 1)])).status_code == 503


def test_V9_results_page_serves_measured_views():
    r = C.get("/api/results").json()
    assert r["home"] == C.get("/api/home").json() and r["lab"] == C.get("/api/lab").json()


def test_V5_endpoint_runs_gpusim_simulate(monkeypatch):
    calls = []
    real = sim_runner.simulate
    monkeypatch.setattr(sim_runner, "simulate", lambda *a, **k: calls.append(k["policy"]) or real(*a, **k))
    run(body([job(1, 0, 1, 1)], "pbf"))
    assert calls == ["pbf"]


def test_V1_S2_setup_carries_all_page_words():
    t = C.get("/api/setup").json()["text"]
    assert t["doc_title"] and t["title"] and t["intro"] and t["label"]["id"] == "simulated"
    need = {"servers", "gpus_per_server", "policy", "user", "ngpu", "duration", "add", "example", "clear", "play",
            "pause", "step", "reset", "speed", "clock", "queue", "running", "finished", "upcoming", "rejected",
            "mean_jct", "mean_wait", "pred_note", "server", "idle", "none"}
    assert need <= set(t["words"]), need - set(t["words"])
    assert [n["to"] for n in t["nav"]] == ["/", "/results"]


@pytest.mark.parametrize("name,url,b", __import__("api.fixtures", fromlist=["POSTS"]).POSTS)
def test_S3_post_fixture_equals_live_response(name, url, b):
    import json
    from helpers import WEB
    f = WEB / "web" / "src" / "fixtures" / f"{name}.json"
    assert json.loads(f.read_text(encoding="utf-8")) == C.post(url, json=b).json()
