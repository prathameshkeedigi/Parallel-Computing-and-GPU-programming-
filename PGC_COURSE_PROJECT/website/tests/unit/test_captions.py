"""A6: captions use only the templates of DESIGN_WEB 7, filled with record values."""
import re
import pytest
from core import captions as C, frames as F, loaders, sim_runner as S
from test_frames import RUNS, IDS, STRICT

TEMPLATES = [r"t = (?P<t>[\d.]+) s: (?P<job>\w+) arrives \(needs (?P<ngpu>\d+) GPUs?\)\.",
             r"t = (?P<t>[\d.]+) s: (?P<job>\w+) starts on GPU (?P<gpus>[\d+]+)\.",
             r"(?P<job>\w+) started ahead of (?P<other>\w+), which was ahead of it in the queue\.",
             r"t = (?P<t>[\d.]+) s: (?P<job>\w+) finishes\.",
             r"(?P<job>\w+) was reserved for t = (?P<reserved>[\d.]+) s and started (?P<delay>[\d.]+) s later\."]


@pytest.mark.parametrize("name,pol,online,recs", RUNS, ids=IDS)
def test_A6_captions_are_templates_filled_with_record_values(name, pol, online, recs):
    by, fmt = {r["id"]: r for r in recs}, C.fmt
    for t, lines in C.captions(recs, pol, online).items():
        assert t in F.event_times(recs) and lines
        for line in lines:
            m = next((m for p in TEMPLATES if (m := re.fullmatch(p, line))), None)
            assert m, line
            d, r = m.groupdict(), by[m["job"]]
            if "t" in d:
                assert d["t"] == fmt(t)
            assert d.get("ngpu") in (None, str(r["ngpu"]))
            assert d.get("gpus") in (None, "+".join(map(str, r["gpus"])))
            if "other" in d:
                o = by[d["other"]]
                assert o["arrival"] <= t < o["start"] and r["start"] == t
            if "reserved" in d:
                assert (d["reserved"], d["delay"]) == (fmt(r["reserved"]), fmt(r["head_delay"]))


@pytest.mark.parametrize("name,pol,online,recs", [r for r in RUNS if r[1] in STRICT], ids=lambda x: str(x)[:20])
def test_A6_strict_policies_never_get_the_ahead_caption(name, pol, online, recs):
    assert not any("ahead of" in l for ls in C.captions(recs, pol, online).values() for l in ls)


def test_A6_example_backfill_captions():
    recs = F.records_from_result(S.run_example("backfill"), S.example_jobs(), gpus_per_server=4)
    cap = C.captions(recs, "backfill", True)
    assert "C started ahead of B, which was ahead of it in the queue." in cap[0]
    assert "B was reserved for t = 4 s and started 2 s later." in cap[6]
