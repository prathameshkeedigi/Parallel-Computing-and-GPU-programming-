"""Tests for R14-R16, derived from REQUIREMENTS.md. Fixture rows and expected values are written by hand."""
import pytest
from gpusim.traces import load_helios, cluster_for

HDR = "job_id,user,vc,gpu_num,cpu_num,node_num,state,submit_time,start_time,end_time,duration,queue\n"
ROWS = [
    "1,u,vcA,1,1,1,COMPLETED,2020-06-01 00:00:10,2020-06-01 00:00:20,2020-06-01 00:01:20,60,10",  # keep
    "2,u,vcA,0,4,1,COMPLETED,2020-06-01 00:00:11,2020-06-01 00:00:11,2020-06-01 00:00:50,39,0",   # cpu_only
    "3,u,vcA,8,8,1,FAILED,2020-06-01 00:00:00,2020-06-01 00:00:00,2020-06-01 00:00:30,30,0",      # keep (failed held GPUs)
    "4,u,vcA,2,2,1,CANCELLED,2020-06-01 00:00:05,,2020-06-01 00:00:05,0,0",                        # no_run
    "5,u,vcB,4,4,1,COMPLETED,2020-06-01 00:00:01,2020-06-01 00:00:01,2020-06-01 00:00:09,8,0",    # other vc
    "6,u,vcA,1,1,1,COMPLETED,2020-06-08 00:00:00,2020-06-08 00:00:00,2020-06-08 00:00:09,9,0",    # = end -> excluded
    "7,u,vcA,1,1,1,COMPLETED,2020-05-31 23:59:59,2020-06-01 00:00:00,2020-06-01 00:00:09,9,1",    # before start
]

@pytest.fixture
def log(tmp_path):
    p = tmp_path / "cluster_log.csv"; p.write_text(HDR + "\n".join(ROWS) + "\n"); return str(p)

def test_R14_R15_filter_and_mapping(log):
    jobs, info = load_helios(log, vc="vcA", start="2020-06-01 00:00:00", end="2020-06-08 00:00:00")
    # kept: job 3 (arrival 0 s) then job 1 (arrival 10 s)
    assert [j.id for j in jobs] == ["3", "1"]
    assert [(j.arrival, j.num_gpus, j.duration, j.est) for j in jobs] == [(0, 8, 30, 30), (10, 1, 60, 60)]
    assert info["cpu_only"] == 1 and info["no_run"] == 1
    assert info["real_wait"] == {"3": 0, "1": 10}           # start - submit

def test_R15_arrival_relative_to_first_submit_without_start(log):
    jobs, _ = load_helios(log, vc="vcA")
    # kept vcA jobs: 7 (23:59:59), 3 (00:00:00), 1 (00:00:10), 6 (7 days later); origin = 7's submit
    assert [j.id for j in jobs] == ["7", "3", "1", "6"]
    assert [j.arrival for j in jobs] == [0, 1, 11, 7 * 86400 + 1]

def test_R16_cluster_from_quota(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("date,vcA,vcB,total\n2020-06-01,16,12,28\n2020-06-02,24,8,32\n")
    assert cluster_for(str(p), "vcA", "2020-06-01") == (2, 8)     # 16 GPUs / 8
    assert cluster_for(str(p), "vcA", "2020-06-02") == (3, 8)
    with pytest.raises(ValueError):
        cluster_for(str(p), "vcB", "2020-06-01")                   # 12 is not a multiple of 8

def test_R17_scale_arrivals():
    from gpusim import Job
    from gpusim.traces import scale_arrivals
    src = [Job("a", 0, 1, 10), Job("b", 8, 2, 4, est=5)]
    out = scale_arrivals(src, 4)
    assert [(j.id, j.arrival, j.num_gpus, j.duration, j.est) for j in out] == [("a", 0, 1, 10, 10), ("b", 2, 2, 4, 5)]
    assert src[1].arrival == 8                                   # input not modified
