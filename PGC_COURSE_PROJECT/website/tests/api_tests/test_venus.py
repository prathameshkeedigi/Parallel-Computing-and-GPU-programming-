"""REQUIREMENTS.md section 2a (H1-H8): Venus replay."""
import pytest
from fastapi.testclient import TestClient

from api.main import app
from core import venus
from core.paths import simulate
from gpusim.traces import load_helios

C = TestClient(app)
SIX = ("fifo", "sjf", "backfill", "qssf", "pbf", "befifo")
CASES = [("2020-09-01", "vcKeu"), ("2020-09-09", "vcJsw"), ("2020-09-20", "vcYVn")]


@pytest.mark.parametrize("day,vc", CASES)
@pytest.mark.parametrize("pol", SIX)
def test_H5_replay_equals_direct_simulator_run(day, vc, pol):
    nxt = day[:8] + "%02d" % (int(day[8:]) + 1)
    js, _ = load_helios(str(venus.RAW / "cluster_log.csv"), vc=vc, start=day + " 00:00:00", end=nxt + " 00:00:00")
    ref = simulate(js, servers=venus.quota(vc) // 8, gpus_per_server=8, policy=pol, online=True)
    got = venus.replay(day, vc, pol)
    assert len(got["records"]) == len(ref.jobs) > 0
    for r in got["records"]:
        assert (r["start"], r["end"]) == (ref.jobs[r["id"]].start, ref.jobs[r["id"]].end)
    assert sorted(x["id"] for x in got["rejected"]) == sorted(ref.rejected)


def test_H3_days_lists_september_with_usable_vcs():
    d = C.get("/api/venus/days").json()
    assert len(d) == 27 and d[0]["day"] == "2020-09-01" and d[-1]["day"] == "2020-09-27"   # trace ends 09-27
    assert all(venus.quota(v) >= 8 for x in d for v in x["vcs"])
    assert "vcEhP" not in d[0]["vcs"]


def test_H4_H6_endpoint_is_deterministic_and_complete():
    b = {"day": "2020-09-01", "vc": "vcKeu", "policy": "befifo"}
    a1, a2 = C.post("/api/venus/replay", json=b), C.post("/api/venus/replay", json=b)
    assert a1.status_code == 200 and a1.json() == a2.json()
    r = a1.json()["records"][0]
    assert set(r) >= {"id", "arrival", "start", "end", "ngpu", "gpus", "wait", "jct", "real_wait"}
    assert len(r["gpus"]) == r["ngpu"]


@pytest.mark.parametrize("b", [{"day": "2020-08-01", "vc": "vcKeu", "policy": "fifo"},
                               {"day": "2020-09-01", "vc": "nope", "policy": "fifo"},
                               {"day": "2020-09-01", "vc": "vcEhP", "policy": "fifo"},
                               {"day": "2020-09-01", "vc": "vcKeu", "policy": "lifo"}])
def test_H6_bad_input_gets_422(b):
    assert C.post("/api/venus/replay", json=b).status_code == 422
