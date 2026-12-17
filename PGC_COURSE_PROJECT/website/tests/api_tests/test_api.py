"""API tests (REQUIREMENTS_WEB v2, DESIGN_WEB 12.2, 12.5). The page tests of tests/pages/ ported to the JSON the
React pages render, plus S1, S3, S4, WG4. Screen behaviour (buttons, icons) is tested in web/src/*.test.tsx."""
import json
import os
import re

import pytest
from fastapi.testclient import TestClient

from api import fixtures
from api.main import app, create_app
from core import facts, loaders
from core.policies import POLICIES
from design.tokens import LABELS
from helpers import ROOT, WEB

T = dict(zip(loaders.texts().id, loaders.texts().text))
SIX = ("fifo", "sjf", "backfill", "qssf", "pbf", "befifo")
C = TestClient(app)


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"\*\*|`", "", s))


def text(o):
    """All strings under a JSON value, Plotly figures excluded (they carry no page text)."""
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        return "\n".join(text(v) for k, v in o.items() if k not in ("figure", "chart"))
    if isinstance(o, list):
        return "\n".join(text(v) for v in o)
    return ""


def has(o, s):
    return norm(s) in norm(text(o))


def get(url):
    r = C.get(url)
    assert r.status_code == 200, (url, r.status_code, r.text[:300])
    return r.json()


def cards(page):
    return {c["key"]: c for c in page["cards"]}


@pytest.fixture(scope="module")
def home():
    return get("/api/home")


@pytest.fixture(scope="module")
def sched():
    return get("/api/schedulers?upper=0")


@pytest.fixture(scope="module")
def upper():
    return get("/api/schedulers?upper=1")


@pytest.fixture(scope="module")
def lab():
    return get("/api/lab")


def result_cards(page):
    out = [c for c in page.get("cards", []) if c["kind"] in ("card", "highlight")]
    for k in ("example", "first"):
        if k in page:
            out.append(page[k])
    return out


# ---------- page 1 ----------
def test_W1_1_problem_in_at_most_three_sentences(home):
    p = text(home["problem"])
    assert 1 <= len(re.findall(r"[.!?](\s|$)", p)) <= 3 and "GPU" in p and norm(T["GANG_RULE"]) in norm(p)


def test_W1_2_D12_one_highlight_with_the_fair_result(home):
    hl = [c for c in home["cards"] if c["kind"] == "highlight"]
    assert len(hl) == 1
    assert has(hl[0], facts.get("FAIR_PBF_VS_BE").text) and hl[0]["label"]["words"] == LABELS["measured"][0]


def test_W1_3_helios_result_and_open_conclusion(home):
    c = cards(home)
    assert has(c["helios"], facts.get("HELIOS_E14_BE_WINS").text) and c["helios"]["label"]["id"] == "helios"
    assert c["conclusion"]["kind"] == "note" and c["conclusion"]["label"] is None     # a note, not a result
    assert has(c["conclusion"], T["CONCLUSION_OPEN"])


def test_W1_4_cards_link_to_pages_two_four_seven(home):
    assert {"/schedulers", "/lab"} <= {n["to"] for n in home["nav"]}
    assert home["link"]["to"] == "/schedulers"
    later = [n for n in home["nav"] if n["to"] is None]
    assert len(later) == 1 and has(later[0], "Findings and limits")                   # page 7: phase 2


# ---------- page 2 ----------
def test_W2_1_one_tab_per_policy_plus_compare_with_the_rule(sched):
    assert [t["name"] for t in sched["tabs"]] + [sched["compare"]["name"]] == \
        [POLICIES[p].name for p in SIX] + ["Compare"]
    for t, p in zip(sched["tabs"], SIX):
        assert t["id"] == p and has(t, POLICIES[p].rule)


def test_W2_2_A1_A7_each_tab_has_an_animation_with_a_caption_per_step(sched):
    for t in sched["tabs"]:
        a = t["animation"]
        assert len(a["figure"]["frames"]) == len(a["times"]) == len(a["captions"]) >= 2
        assert [f["name"] for f in a["figure"]["frames"]] == a["times"]                  # Previous / Next target
        assert a["captions"][0] != a["captions"][1]                                      # a step changes the caption
        assert a["tables"] and a["tables"][0]["table"]["rows"]                           # table view (D15)


def test_W2_3_runtime_information_per_policy(sched, upper):
    info = {"fifo": "none", "befifo": "none", "sjf": "predicted", "backfill": "predicted", "qssf": "predicted",
            "pbf": "predicted"}
    for t, p in zip(sched["tabs"], SIX):
        assert has(t, f"Runtime information used: {info[p]}") and t["label"]["id"] == "simulated"
    for t, p in zip(upper["tabs"], SIX):
        assert (t["label"]["id"] == "upper_bound") == (p in ("sjf", "backfill"))
        assert has(t, "Runtime information used: true runtime") == (p in ("sjf", "backfill"))


def test_W2_4_compare_two_policies_on_one_clock():
    a = get("/api/compare?a=fifo&b=pbf")
    names = [x["text"] for x in a["figure"]["layout"]["annotations"]]
    assert names == [POLICIES["fifo"].name, POLICIES["pbf"].name]
    assert all(len(f["data"]) == 2 for f in a["figure"]["frames"])                     # both runs in every frame
    assert len(a["times"]) == len(a["captions"]) and len(a["tables"]) == 2
    assert any(l.startswith(POLICIES["pbf"].name + ": ") for c in a["captions"] for l in c)
    assert C.get("/api/compare?a=fifo&b=nope").status_code == 422


def test_W2_5_WG8_summary_table_and_separate_upper_bound_table(sched, upper):
    s = cards(sched)["summary"]
    assert s["label"]["id"] == "simulated" and has(s, "PBF (ours)")
    assert "upper_bound" not in cards(sched)
    u = cards(upper)["upper_bound"]
    assert u["label"]["id"] == "upper_bound" and not has(u, "PBF (ours)")              # never ranked with the rest


def test_W2_6_example_card_with_job_table(sched):
    e = sched["example"]
    assert e["label"]["id"] == "simulated" and e["tables"][0]["columns"][0] == {"name": "Job", "numeric": False,
                                                                                "code": True}


# ---------- page 4 ----------
def test_W4_1_fair_rerun_first_with_verdicts_rule_and_means(lab):
    keys = [c["key"] for c in lab["cards"]]
    assert keys[:4] == ["fair_setup", "fair_verdicts", "fair_extra", "fair_means"] and lab["first"]["key"] == "first"
    v = cards(lab)["fair_verdicts"]
    assert has(v, T["FAIR_RULE"]) and has(v, "pbf wins")
    m = cards(lab)["fair_means"]
    assert has(m, "42.46") and m["chart"]["data"][0]["type"] == "bar"
    assert has(cards(lab)["fair_setup"], T["FAIR_HW"])


def test_W4_2_extra_results_marked_not_preregistered(lab):
    b = cards(lab)["fair_extra"]
    assert has(b, "not pre-registered") and has(b, facts.get("FAIR_QSSF_VS_BE").text)


def test_W4_3_measured_replay_of_chosen_seed_and_policies(lab):
    r = lab["replay"]
    assert r["policies"] == [{"id": p, "name": POLICIES[p].name} for p in ("befifo", "qssf", "pbf")]
    assert r["default"] == ["befifo", "qssf", "pbf"] and r["max"] == 3 and 3 in r["seeds"]
    assert cards(lab)["replay"]["label"]["id"] == "measured"
    a = get("/api/replay?seed=3&policies=qssf,pbf")
    assert all(len(f["data"]) == 2 for f in a["figure"]["frames"]) and len(a["tables"]) == 2
    one = get("/api/replay?seed=3&policies=pbf")
    assert one["figure"]["frames"] and one["captions"]
    for bad in ("seed=3&policies=", "seed=3&policies=pbf,pbf,qssf,befifo", "seed=99&policies=pbf",
                "seed=3&policies=fifo"):
        assert C.get("/api/replay?" + bad).status_code == 422, bad


def test_W4_4_W4_5_WG6_accuracy_and_slowdown_in_the_limits_block(lab):
    b = cards(lab)["fair_limits"]
    for s in (facts.get("LAB_PRED_ACC").text, facts.get("LAB_SLOWDOWN").text, T["SLOWDOWN_RULE"], T["FAIR_LIMITS"],
              T["SLOWDOWN_NOTE"], T["SLOWDOWN_SAME"], "Cause: Not captured"):
        assert has(b, s), s


def test_W4_6_WG7_first_run_separate_and_labelled_not_fair(lab):
    b = lab["first"]
    assert b["label"]["id"] == "not_fair" and has(b, T["FIRST_REASON"])
    first_only = {POLICIES[p].name for p in ("fifo", "sjf", "backfill")}
    fair_only = {POLICIES[p].name for p in ("befifo", "qssf")}
    cells = lambda c: {x for t in c["tables"] for row in t["rows"] for x in row}
    assert all(not cells(c) & first_only for c in lab["cards"])                           # WG7: never mixed
    assert not cells(b) & fair_only


# ---------- all pages ----------
PAGES = ("/api/home", "/api/schedulers?upper=1", "/api/lab")


@pytest.mark.parametrize("url", PAGES)
def test_WG5_D13_every_result_block_has_one_label_in_words(url):
    res = result_cards(get(url))
    assert res
    for c in res:
        assert c["label"] and c["label"]["words"] == LABELS[c["label"]["id"]][0], c["key"]


@pytest.mark.parametrize("url", PAGES)
def test_WG6_every_result_block_shows_its_limits(url):
    for c in result_cards(get(url)):
        assert c["limits"].startswith("Limits: ") and any(norm(s) in norm(c["limits"]) for s in T.values()), c["key"]


@pytest.mark.parametrize("url", PAGES)
def test_D12_at_most_one_highlight(url):
    assert sum(c["kind"] == "highlight" for c in get(url)["cards"]) <= 1


def test_D18_every_page_has_its_own_title():
    titles = [get(u)["doc_title"] for u in PAGES]
    assert len(set(titles)) == 3 and all(t.strip() for t in titles)


# ---------- web stack (S1, S3, S4) and read-only (WG4) ----------
def test_S1_only_simulate_and_venus_replay_take_post():
    post = {r.path for r in app.routes if "POST" in (getattr(r, "methods", set()) or set())}
    methods = {m for r in app.routes for m in getattr(r, "methods", set()) or set()}
    assert post == {"/api/simulate", "/api/venus/replay"} and methods <= {"GET", "HEAD", "POST"}, (post, methods)


def snapshot():
    skip = {"test_logs", "__pycache__", ".pytest_cache", "node_modules", "dist"}
    out = {}
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in skip and not x.startswith(".git")]
        for f in files:
            p = os.path.join(d, f)
            s = os.stat(p)
            out[p] = (s.st_size, s.st_mtime_ns)
    return out


def test_WG4_S1_calling_every_endpoint_writes_no_file():
    before = snapshot()
    for _, url in fixtures.FIXTURES:
        C.get(url)
    assert snapshot() == before


@pytest.mark.parametrize("name,url", fixtures.FIXTURES)
def test_S3_fixture_equals_live_response(name, url):
    f = WEB / "web" / "src" / "fixtures" / f"{name}.json"
    assert f.exists(), f"{f} missing: run python -m api.fixtures"
    assert json.loads(f.read_text(encoding="utf-8")) == get(url), name


def test_S4_every_page_url_returns_the_page(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    c = TestClient(create_app(tmp_path))
    for path in ("/", "/schedulers", "/lab"):
        r = c.get(path)
        assert r.status_code == 200 and "id=root" in r.text, path
    assert c.get("/api/home").status_code == 200
    assert c.get("/api/nothing").status_code == 404                                    # API typos are not pages
