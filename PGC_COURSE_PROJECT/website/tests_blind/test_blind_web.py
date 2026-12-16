"""Blind tests for the Project 23 website (rule Q6 of website/REQUIREMENTS_WEB.md).

Written only from REQUIREMENTS_WEB.md, the interface contract given to the blind tester, and the
result files the requirements name. No website code was read. Interpretations are listed in
website/AMBIGUITIES_WEB.md (numbers "AMB-n" below refer to that file).

Run from website/:  python -m pytest -q -p no:warnings tests_blind
"""
import csv
import glob
import hashlib
import html
import json
import os
import re
import sys

import pytest
from streamlit.testing.v1 import AppTest

WEB = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(WEB, ".."))
APP = os.path.join(WEB, "app.py")
sys.path.insert(0, WEB)
sys.path.insert(0, os.path.join(ROOT, "simulator"))

FAIR_SUMMARY = os.path.join(ROOT, "lab_dual", "results_fair", "fair_summary.csv")
FAIR_PAIRS = os.path.join(ROOT, "lab_dual", "results_fair", "fair_pairs.csv")
FAIR_DIR = os.path.join(ROOT, "results_fair_seeds1-10")
DUAL_DIR = os.path.join(ROOT, "lab_dual", "results_dual")
EXAMPLE_JOBS = os.path.join(WEB, "data", "example_jobs.csv")
EXAMPLE_HIST = os.path.join(WEB, "data", "example_history.csv")

LABELS = ["Measured on real GPUs", "Simulated", "Simulated on real trace (Helios)",
          "Upper bound (true runtime)", "Not fair (first lab run)", "Validation"]
POLICY_IDS = ["fifo", "sjf", "backfill", "qssf", "pbf", "befifo"]

# ---------------------------------------------------------------- helpers


def _run(page=None):
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page:
        at.switch_page(page).run()
    return at


@pytest.fixture(scope="module")
def home():
    return _run()


@pytest.fixture(scope="module")
def sched():
    return _run("pages/schedulers.py")


@pytest.fixture(scope="module")
def lab():
    return _run("pages/lab.py")


def _walk(node):
    yield node
    ch = getattr(node, "children", None)
    if isinstance(ch, dict):
        for c in ch.values():
            yield from _walk(c)


def _strip(s):
    s = re.sub(r"<[^>]+>", " ", str(s))
    return html.unescape(s)


def _node_text(n):
    t = getattr(n, "type", "")
    try:
        if t in ("table", "dataframe", "arrow_data_frame"):
            df = n.value
            return " ".join(map(str, df.columns)) + "\n" + df.to_string()
        if t == "tab" or t == "expander":
            return str(getattr(n, "label", ""))
        if t == "metric":
            return f"{n.label} {n.value} {getattr(n, 'delta', '')}"
        if t == "page_link":
            return str(n.proto.label)
        if t == "plotly_chart":
            return ""
        v = getattr(n, "value", None)
        if isinstance(v, str):
            return _strip(v)
        b = getattr(getattr(n, "proto", None), "body", None)
        if isinstance(b, str):
            return _strip(b)
    except Exception:
        return ""
    return ""


def text_of(node):
    return "\n".join(x for x in (_node_text(n) for n in _walk(node)) if x)


def page_text(at):
    return text_of(at._tree)


def tables(node):
    """All table / dataframe elements below node, as pandas DataFrames."""
    out = []
    for n in _walk(node):
        if getattr(n, "type", "") in ("table", "dataframe", "arrow_data_frame"):
            try:
                out.append(n.value)
            except Exception:
                pass
    return out


def plotly(node):
    out = []
    for n in _walk(node):
        if getattr(n, "type", "") == "plotly_chart":
            try:
                out.append(json.loads(n.proto.spec))
            except Exception:
                out.append({})
    return out


def numbers_in(s):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", str(s))]


def df_numbers(df):
    vals = []
    for col in df.columns:
        vals += numbers_in(col)
    for row in df.itertuples(index=True):
        for v in row:
            vals += numbers_in(v)
    return vals


def has_value(vals, v, tol=0.0051):
    # a value counts as shown if it appears rounded to 2 or 3 decimals (or exactly)
    return any(abs(x - v) <= tol for x in vals)


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def tab_by_label(at, word):
    for t in _walk(at._tree):
        if getattr(t, "type", "") == "tab" and word.lower() in str(t.label).lower():
            return t
    return None


POLICY_TAB_WORD = {"fifo": None, "sjf": "SJF", "backfill": "backfill", "qssf": "QSSF",
                   "pbf": "PBF", "befifo": "BestEffortFIFO"}


def policy_tab(at, pid):
    tabs = [t for t in _walk(at._tree) if getattr(t, "type", "") == "tab"]
    if pid == "fifo":   # the tab whose label is exactly FIFO (not BestEffortFIFO)
        for t in tabs:
            if re.fullmatch(r"\W*FIFO\W*", _strip(t.label).strip()) or _strip(t.label).strip().endswith(" FIFO") and "Best" not in t.label:
                return t
        return None
    return next((t for t in tabs if POLICY_TAB_WORD[pid].lower() in str(t.label).lower()), None)


# ---------------------------------------------------------------- expected values (worked by hand)

# fair_summary.csv, 10-seed means (W4.1), computed by hand / python from the CSV:
#   befifo: avg_jct (43.422+33.545+49.95+55.472+62.011+22.041+32.863+51.469+39.701+34.107)/10 = 42.458
#           wait2 73.332, max wait 96.584, makespan 179.492
#   qssf:   37.577, 56.124, 130.784, 186.925
#   pbf:    (35.437+29.472+43.085+54.815+43.086+20.053+23.908+48.756+35.014+29.926)/10 = 36.355
#           wait2 53.776, max wait 129.452, makespan 185.636
# README 6.4 table gives the same values rounded: 42.46/73.33/96.58/179.49 etc.
FAIR_MEANS = {"befifo": [42.458, 73.332, 96.584, 179.492],
              "qssf": [37.577, 56.124, 130.784, 186.925],
              "pbf": [36.355, 53.776, 129.452, 185.636]}

# First lab run (lab_dual/results_dual/sched_<p>_seed1-3.csv), mean jct_s per file, then mean of 3 seeds:
#   fifo (42.228+26.118+43.863)/3 = 37.40 ; sjf (26.982+23.298+26.155)/3 = 25.48
#   backfill (38.276+25.962+35.962)/3 = 33.40 ; pbf (32.999+22.959+22.565)/3 = 26.17   (= README 6.2)
FIRST_RUN_JCT = {"fifo": 37.40, "sjf": 25.48, "backfill": 33.40, "pbf": 26.17}

# Prediction accuracy (W4.4): 300 rows in sched_pbf_r18_seed*.csv; ratio = pred_s / (end_s - start_s);
# 239 rows with 0.5 <= ratio <= 2 -> 79.67 % -> "79.7"; 51 rows with ratio < 0.5 -> 17.0 %.


def _example_jobs():
    from gpusim import Job
    return [Job(r["id"], float(r["arrival"]), int(r["ngpu"]), float(r["duration"]), user=r["user"])
            for r in read_csv(EXAMPLE_JOBS)]


def _example_hist():
    return [(r["user"], int(r["ngpu"]), float(r["runtime_s"])) for r in read_csv(EXAMPLE_HIST)]


def _gold(pid, upper=False):
    """Direct gpusim call (golden). Assumptions AMB-7: 1 server x 4 GPUs, startup_s=0,
    online=True for SJF/backfill unless 'upper' (true runtime)."""
    from gpusim import simulate
    online = pid in ("sjf", "backfill") and not upper
    return simulate(_example_jobs(), servers=1, gpus_per_server=4, policy=pid,
                    history=_example_hist(), online=online)


# Hand check of the golden numbers for the example (5 jobs; A 2 GPU 4 s, B 4 GPU 1 s, C 2 GPU 6 s,
# D 1 GPU 3 s at t=0; E 1 GPU 2 s at t=2):
#   FIFO: A 0-4, B 4-5, C 5-11, D 5-8, E 5-7 -> JCT 4,5,11,8,5 = 33/5 = 6.6; wait 0,4,5,5,3 = 3.4; makespan 11
#   BestEffortFIFO: A 0-4, C 0-6, D 4-7, E 4-6, B 7-8 -> JCT 4,8,6,7,4 = 29/5 = 5.8; wait 2.6; makespan 8
#   Others from gpusim: SJF(pred) 4.4/1.2/8, backfill(pred) 6.8/3.6/10, QSSF 6.0/2.8/11, PBF 5.8/2.6/11;
#   true runtime: SJF 4.4/1.2/10, backfill 5.0/1.8/11.
GOLD_DEFAULT = {"fifo": (6.6, 3.4, 11.0), "sjf": (4.4, 1.2, 8.0), "backfill": (6.8, 3.6, 10.0),
                "qssf": (6.0, 2.8, 11.0), "pbf": (5.8, 2.6, 11.0), "befifo": (5.8, 2.6, 8.0)}
GOLD_UPPER = {"sjf": (4.4, 1.2, 10.0), "backfill": (5.0, 1.8, 11.0)}


# ---------------------------------------------------------------- smoke


def test_pages_run_without_exception(home, sched, lab):
    for at in (home, sched, lab):
        assert not at.exception, [e.value for e in at.exception]


# ---------------------------------------------------------------- global rules


def test_WG1_page4_numbers_match_fair_summary(lab):
    # every per-seed value of fair_summary.csv (4 metrics x 30 rows = 120) appears in a page-4 table
    vals = []
    for df in tables(lab._tree):
        vals += df_numbers(df)
    missing = []
    for r in read_csv(FAIR_SUMMARY):
        for k in ("avg_jct_s", "avg_wait_2gpu_s", "max_wait_s", "makespan_s"):
            if not has_value(vals, float(r[k])):
                missing.append((r["seed"], r["policy"], k, r[k]))
    assert not missing, missing[:10]


def test_WG3_unrerunnable_values_carry_note(home, sched, lab):
    for at in (home, sched, lab):
        t = page_text(at)
        if "44,120" in t or "44120" in t or "15,793" in t or "15793" in t:
            assert "script not saved; cannot be re-run" in t


def _hash_tree():
    h = {}
    for d, dirs, files in os.walk(ROOT):
        rel = os.path.relpath(d, ROOT)
        top = rel.split(os.sep)[0]
        if top in ("website", "traces") or "__pycache__" in rel or ".pytest_cache" in rel:
            dirs[:] = [] if top in ("website", "traces") else dirs
            continue
        for f in files:
            p = os.path.join(d, f)
            st = os.stat(p)
            if st.st_size < 5_000_000:
                with open(p, "rb") as fh:
                    h[p] = hashlib.sha1(fh.read()).hexdigest()
            else:
                h[p] = (st.st_size, st.st_mtime_ns)
    return h


def test_WG4_read_only():
    before = _hash_tree()
    at = _run()
    at.switch_page("pages/schedulers.py").run()
    at.toggle(key="upper_bound").set_value(True).run()
    at.button(key="next_fifo").click().run()
    at.switch_page("pages/lab.py").run()
    at.multiselect(key="replay_policies").set_value(["befifo", "qssf", "pbf"]).run()
    after = _hash_tree()
    changed = [p for p in set(before) | set(after) if before.get(p) != after.get(p)]
    assert not changed, changed[:10]


def _has_icon(s):
    return bool(re.search(r"[←-⯿\U0001F000-\U0001FFFF]|:material/[a-z_]+:|:[a-z_]+:", s))


def test_WG5_labels_present_with_icon(home, sched, lab):
    expected = {"home": (home, ["Measured on real GPUs"]),
                "schedulers": (sched, ["Simulated"]),
                "lab": (lab, ["Measured on real GPUs", "Not fair (first lab run)"])}
    for name, (at, labs) in expected.items():
        elems = [_node_text(n) + " " + str(getattr(getattr(n, "proto", None), "icon", "") or "")
                 for n in _walk(at._tree)]
        for lab_text in labs:
            hits = [e for e in elems if lab_text in e]
            assert hits, f"{name}: label '{lab_text}' missing"
            assert any(_has_icon(e) for e in hits), f"{name}: label '{lab_text}' has no icon"


def test_WG5_no_unknown_label_variants(home, sched, lab):
    # interpretation AMB-2: label words used must be one of the six fixed labels
    for at in (home, sched, lab):
        t = page_text(at)
        assert "Measured on real GPU " not in t and "Not fair (first run)" not in t


def test_WG6_limits_beside_lab_results(lab):
    t = page_text(lab).lower()
    # README 6.4 limits
    assert "synthetic" in t
    assert "independent" in t
    # README 6.2: first run not fair because of profiled runtimes
    assert "profiled" in t


def test_WG6_limits_beside_home_result(home):
    t = page_text(home).lower()
    assert any(k in t for k in ("synthetic", "one machine", "independent", "2 gpus", "two gpus",
                                "30 jobs", "noise", "limit")), "no limit text near the highlighted result"


FAIR_JCT_VALUES = [float(r["avg_jct_s"]) for r in read_csv(FAIR_SUMMARY)]


def _first_run_jct_values():
    vals = []
    for p in ("fifo", "sjf", "backfill", "pbf"):
        for f in sorted(glob.glob(os.path.join(DUAL_DIR, f"sched_{p}_seed*.csv"))):
            r = read_csv(f)
            vals.append(sum(float(x["jct_s"]) for x in r) / len(r))
    return vals


FIRST_JCT_VALUES = _first_run_jct_values() + list(FIRST_RUN_JCT.values())


def _mixed(vals):
    fair = list(FAIR_JCT_VALUES) + [m[0] for m in FAIR_MEANS.values()]
    # values only in one source (drop near-coincidences between the two sources)
    fair_only = [v for v in fair if not has_value(FIRST_JCT_VALUES, v, 0.02)]
    first_only = [v for v in FIRST_JCT_VALUES if not has_value(fair, v, 0.02)]
    return (any(has_value(vals, v, 0.006) for v in fair_only)
            and any(has_value(vals, v, 0.006) for v in first_only))


def test_WG7_no_table_mixes_lab_runs(lab):
    for df in tables(lab._tree):
        assert not _mixed(df_numbers(df)), df.to_string()[:500]
        txt = df.to_string()
        assert not ("BestEffortFIFO" in txt and re.search(r"\bSJF\b", txt)), txt[:500]


def test_WG7_no_chart_mixes_lab_runs(lab):
    for spec in plotly(lab._tree):
        vals = numbers_in(json.dumps(spec.get("data", [])))
        assert not _mixed(vals)


def test_WG8_true_runtime_rows_labelled(lab, sched):
    # page 4: any table with SJF or backfill rows from the first run carries "Not fair"/"profiled"/"Upper bound"
    t_page = page_text(lab)
    for df in tables(lab._tree):
        txt = df.to_string() + " " + " ".join(map(str, df.columns))
        if re.search(r"\bSJF\b", txt) or re.search(r"backfill", txt, re.I) and "PBF" not in txt:
            assert re.search(r"Not fair|profiled|Upper bound", txt + t_page)
    assert "Not fair (first lab run)" in t_page


def test_WG8_upper_bound_label_when_true_runtime(sched):
    at = _run("pages/schedulers.py")
    at.toggle(key="upper_bound").set_value(True).run()
    assert not at.exception
    assert "Upper bound" in page_text(at)


def test_WG9_kueue_wording(home, sched, lab):
    for at in (home, sched, lab):
        t = page_text(at)
        bad = [m.start() for m in re.finditer(r"Kueue(?!-style)", t)]
        assert not bad, t[max(0, bad[0] - 60): bad[0] + 60] if bad else ""


BANNED_CLAIMS = ["pbf beats sjf", "backfill improves on qssf", "pbf is better than besteffortfifo",
                 "caused by prediction accuracy", "beats industry", "beats p12", "results hold across helios",
                 "we measured parallel speed-up", "ml was used in the lab"]


def test_WG9_no_cannot_claims(home, sched, lab):
    for at in (home, sched, lab):
        for n in _walk(at._tree):
            s = _node_text(n).lower()
            if "cannot" in s or "not tested" in s:
                continue   # quoting the README 8 "cannot claim" list is allowed (AMB-4)
            for b in BANNED_CLAIMS:
                assert b not in s, s[:300]


# ---------------------------------------------------------------- page 1


def test_W1_1_problem_in_at_most_3_sentences(home):
    cands = [_node_text(n) for n in _walk(home._tree)
             if getattr(n, "type", "") in ("markdown", "caption", "text")
             and re.search(r"gang|all (of )?its gpus|all gpus .*at once|all .*gpus .*free at once", _node_text(n).lower())]
    assert cands, "no problem statement mentioning the gang rule (AMB-5)"
    s = min(cands, key=len)
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", s.strip()) if x.strip()]
    assert len(sentences) <= 3, s
    low = s.lower()
    assert "gpu" in low and "wait" in low


def test_W1_2_highlight_pbf_vs_befifo(home):
    t = page_text(home)
    assert "PBF" in t and "BestEffortFIFO" in t
    assert re.search(r"10\s*(of|/)\s*10", t)
    # sign_test_p from fair_pairs.csv row befifo,pbf = 0.002
    p = next(r for r in read_csv(FAIR_PAIRS) if r["a"] == "befifo" and r["b"] == "pbf")["sign_test_p"]
    assert p in t
    assert "Measured on real GPUs" in t


def test_W1_3_helios_result_and_open_conclusion(home):
    # e14_stats.csv: "B better (months won A 0, B 4)" with A=pbf, B=befifo -> BestEffortFIFO 4 of 4
    rows = read_csv(os.path.join(ROOT, "simulator", "e14_stats.csv"))
    r = next(x for x in rows if x["A"] == "pbf" and x["scope"] == "all 4 months")
    assert "B 4" in r["decision"]
    t = page_text(home)
    assert re.search(r"4\s*(of|/)\s*4", t)
    assert "Helios" in t
    assert re.search(r"\bopen\b", t, re.I)


def test_W1_4_links_to_pages_2_and_4(home):
    links = home.get("page_link")
    pages = " ".join(str(l.proto.page) + " " + str(l.proto.label) for l in links)
    assert "schedulers" in pages
    assert "lab" in pages


# ---------------------------------------------------------------- page 2


def test_W2_1_one_tab_per_policy(sched):
    labels = [_strip(t.label) for t in _walk(sched._tree) if getattr(t, "type", "") == "tab"]
    joined = " | ".join(labels)
    for word in ["SJF", "EASY backfill", "QSSF", "PBF", "Kueue-style BestEffortFIFO"]:
        assert any(word in l for l in labels), (word, joined)
    assert any(re.search(r"(^|\W)FIFO(\W|$)", l) and "Best" not in l for l in labels), joined


RULE_WORDS = {"fifo": ["arrival"], "sjf": ["shortest"], "backfill": ["reservation"],
              "qssf": ["gpu-time", "gpu time"], "pbf": ["predict"], "befifo": ["fit"]}


def test_W2_1_rule_text_from_readme_section4(sched):
    for pid, words in RULE_WORDS.items():
        tab = policy_tab(sched, pid)
        assert tab is not None, pid
        t = text_of(tab).lower()
        assert any(w in t for w in words), (pid, t[:300])


def test_W2_2_each_tab_has_animation(sched):
    for pid in POLICY_IDS:
        tab = policy_tab(sched, pid)
        assert tab is not None, pid
        figs = plotly(tab)
        assert figs, f"no chart in tab {pid}"
        assert any(f.get("frames") for f in figs), f"no animation frames in tab {pid}"


def test_A1_play_button_and_slider(sched):
    figs = [f for f in plotly(sched._tree) if f.get("frames")]
    assert figs
    for f in figs:
        lay = f.get("layout", {})
        assert lay.get("sliders"), "no slider"
        um = json.dumps(lay.get("updatemenus", []))
        assert "animate" in um, "no Play/Pause button"


def test_A4_frame_per_event_fifo(sched):
    # FIFO example events (arrivals 0,2; starts 0,4,5; finishes 4,5,7,8,11) -> 7 distinct times
    res = _gold("fifo")
    times = {0.0, 2.0}
    for r in res.jobs.values():
        times |= {r.start, r.end}
    assert times == {0.0, 2.0, 4.0, 5.0, 7.0, 8.0, 11.0}
    tab = policy_tab(sched, "fifo")
    figs = [f for f in plotly(tab) if f.get("frames")]
    assert figs
    assert len(figs[0]["frames"]) >= len(times)


RUNTIME_INFO = {"fifo": ["none", "no runtime"], "befifo": ["none", "no runtime"],
                "qssf": ["predicted"], "pbf": ["predicted"], "sjf": ["predicted"], "backfill": ["predicted"]}


def test_W2_3_runtime_information_per_tab(sched):
    for pid, words in RUNTIME_INFO.items():
        t = text_of(policy_tab(sched, pid)).lower()
        assert any(w in t for w in words), (pid, t[:400])


def test_W2_3_true_runtime_switch_labels_upper_bound():
    at = _run("pages/schedulers.py")
    at.toggle(key="upper_bound").set_value(True).run()
    for pid in ("sjf", "backfill"):
        t = text_of(policy_tab(at, pid))
        assert "Upper bound" in t, pid
        assert "true runtime" in t.lower(), pid
    for pid in ("fifo", "befifo", "qssf", "pbf"):
        assert "Upper bound" not in text_of(policy_tab(at, pid)), pid


def test_W2_4_compare_mode_two_policies():
    at = _run("pages/schedulers.py")
    a, b = at.selectbox(key="cmp_a"), at.selectbox(key="cmp_b")
    assert len(a.options) >= 6 and len(b.options) >= 6
    # AMB-8: option values are the policy ids (contract); labels are shown via format_func
    a.set_value("fifo").run()
    at.selectbox(key="cmp_b").set_value("befifo").run()
    assert not at.exception
    tab = tab_by_label(at, "compare")
    assert tab is not None, "no Compare tab"
    figs = plotly(tab)
    assert figs, "no chart in Compare tab"
    if len(figs) >= 2:
        n0 = [fr.get("name") for fr in figs[0].get("frames", [])]
        n1 = [fr.get("name") for fr in figs[1].get("frames", [])]
        assert n0 and n0 == n1, "the two players do not share one clock"
    else:
        assert figs[0].get("frames")


def _summary_rows(at):
    """Find the summary table: the table that has a row for every policy."""
    for df in tables(at._tree):
        txt = df.to_string()
        if all(w in txt for w in ("SJF", "QSSF", "PBF", "BestEffortFIFO")):
            return df
    return None


def _row_for(df, pid):
    for row in df.itertuples(index=True):
        s = " ".join(map(str, row))
        if pid == "fifo":
            ok = re.search(r"(^|\W)FIFO(\W|$)", s) and "Best" not in s
        elif pid == "backfill":
            ok = re.search(r"backfill", s, re.I) and "PBF" not in s
        else:
            ok = POLICY_TAB_WORD[pid] in s
        if ok:
            return numbers_in(s)
    return None


def test_W2_5_summary_table_matches_gpusim(sched):
    for pid, exp in GOLD_DEFAULT.items():   # golden recheck of the hand numbers
        m = _gold(pid).metrics
        assert (round(m["avg_jct"], 2), round(m["avg_wait"], 2), round(m["makespan"], 2)) == exp, pid
    df = _summary_rows(sched)
    assert df is not None, "no summary table with all policies"
    for pid, exp in GOLD_DEFAULT.items():
        nums = _row_for(df, pid)
        assert nums is not None, pid
        for v in exp:
            assert has_value(nums, v, 0.051), (pid, exp, nums)
    assert "Simulated" in page_text(sched)


def test_W2_5_summary_table_upper_bound_switch():
    # AMB-9: with the switch on, true-runtime values may appear in the table only if the row is labelled
    # "Upper bound" (WG8); otherwise the table must keep the predicted (default) values.
    at = _run("pages/schedulers.py")
    at.toggle(key="upper_bound").set_value(True).run()
    df = _summary_rows(at)
    assert df is not None
    for pid, exp in GOLD_UPPER.items():
        m = _gold(pid, upper=True).metrics
        assert (round(m["avg_jct"], 2), round(m["avg_wait"], 2), round(m["makespan"], 2)) == exp
        row_txt = next(" ".join(map(str, r)) for r in df.itertuples()
                       if (pid == "sjf" and "SJF" in " ".join(map(str, r)))
                       or (pid == "backfill" and re.search("backfill", " ".join(map(str, r)), re.I)))
        nums = numbers_in(row_txt)
        shows_upper = all(has_value(nums, v, 0.051) for v in exp)
        shows_default = all(has_value(nums, v, 0.051) for v in GOLD_DEFAULT[pid])
        assert shows_default or shows_upper, (pid, row_txt)
        if shows_upper and not shows_default:
            assert "Upper bound" in row_txt, row_txt


def test_W2_6_example_job_set_properties():
    rows = read_csv(EXAMPLE_JOBS)
    ng = [int(r["ngpu"]) for r in rows]
    assert any(n > 1 for n in ng) and all(1 <= n <= 4 for n in ng)
    # a moment where the first job in arrival order is blocked: under FIFO some job waits
    res = _gold("fifo")
    assert any(r.start > float(next(x for x in rows if x["id"] == j)["arrival"]) for j, r in res.jobs.items())


def test_W2_6_identical_pairs_stated(sched):
    sch = {p: {j: (r.start, r.end, tuple(r.gpus)) for j, r in _gold(p).jobs.items()} for p in POLICY_IDS}
    pairs = [(a, b) for i, a in enumerate(POLICY_IDS) for b in POLICY_IDS[i + 1:] if sch[a] == sch[b]]
    t = page_text(sched).lower()
    for a, b in pairs:
        assert "identical" in t or "same schedule" in t, (a, b)


def test_A6_caption_times_are_event_times():
    at = _run("pages/schedulers.py")
    events = {0.0, 2.0, 4.0, 5.0, 7.0, 8.0, 11.0}   # FIFO example, see test_A4
    seen = []
    for _ in range(4):
        at.button(key="next_fifo").click().run()
        assert not at.exception
        t = text_of(policy_tab(at, "fifo"))
        for m in re.finditer(r"t\s*=\s*(\d+(?:\.\d+)?)", t):
            seen.append(float(m.group(1)))
    assert seen, "no 't = ...' caption in FIFO tab"
    assert all(s in events for s in seen), seen


def test_A7_step_forward_and_back_without_play():
    at = _run("pages/schedulers.py")
    t0 = text_of(policy_tab(at, "fifo"))
    at.button(key="next_fifo").click().run()
    t1 = text_of(policy_tab(at, "fifo"))
    assert t1 != t0, "next did not change the FIFO tab"
    at.button(key="prev_fifo").click().run()
    assert text_of(policy_tab(at, "fifo")) == t0, "prev did not return to the first step"


# ---------------------------------------------------------------- page 4


def test_W4_1_ten_seed_means(lab):
    vals = []
    for df in tables(lab._tree):
        vals += df_numbers(df)
    for pid, ms in FAIR_MEANS.items():
        for v in ms:
            assert has_value(vals, v), (pid, v)


def test_W4_1_preregistered_verdicts_and_rule(lab):
    t = page_text(lab)
    low = t.lower()
    pairs = read_csv(FAIR_PAIRS)
    for r in pairs:
        if r["question"] == "yes":
            assert r["verdict"].lower() in low, r["verdict"]
            assert r["sign_test_p"] in t, r["sign_test_p"]
    assert re.search(r"9\s*(of|/)\s*10", t), "rule R27 (>= 9 of 10 seeds) not stated"


def test_W4_2_not_preregistered_marked(lab):
    assert "not pre-registered" in page_text(lab).lower()


def _sched_file(pid, seed):
    name = {"befifo": "befifo", "qssf": "qssf_r18", "pbf": "pbf_r18"}[pid]
    return os.path.join(FAIR_DIR, f"sched_{name}_seed{seed}.csv")


def test_W4_3_replay_controls_and_chart():
    at = _run("pages/lab.py")
    sb = at.selectbox(key="replay_seed")
    assert [int(float(o)) for o in sb.options] == list(range(1, 11)) or \
        sorted(int(float(o)) for o in sb.options) == list(range(1, 11))
    sb.set_value(3).run()
    at.multiselect(key="replay_policies").set_value(["befifo", "pbf"]).run()
    assert not at.exception
    specs = plotly(at._tree)
    blob = json.dumps(specs)
    # seed 3 files contain jobs J01..J30
    ids = [r["job"] for r in read_csv(_sched_file("pbf", 3))]
    assert len(ids) == 30
    assert all(j in blob for j in ids), "replay does not show all 30 jobs"
    assert any(s.get("frames") for s in specs), "replay is not animated"


def test_W4_3_replay_changes_with_seed():
    at = _run("pages/lab.py")
    at.multiselect(key="replay_policies").set_value(["pbf"]).run()
    at.selectbox(key="replay_seed").set_value(1).run()
    a = json.dumps(plotly(at._tree))
    at.selectbox(key="replay_seed").set_value(3).run()
    b = json.dumps(plotly(at._tree))
    assert a != b


def test_W4_3_replay_bars_from_sched_file():
    # A2 for measured runs: every job's (start_s, end_s) of seed 3 PBF appears in the figure data
    at = _run("pages/lab.py")
    at.selectbox(key="replay_seed").set_value(3).run()
    at.multiselect(key="replay_policies").set_value(["pbf"]).run()
    vals = numbers_in(json.dumps(plotly(at._tree)))
    rows = read_csv(_sched_file("pbf", 3))
    missing = [r["job"] for r in rows
               if not (has_value(vals, float(r["end_s"]), 0.051)
                       or has_value(vals, float(r["end_s"]) - float(r["start_s"]), 0.051))]
    assert not missing, missing


def test_W4_3_up_to_three_policies():
    at = _run("pages/lab.py")
    at.multiselect(key="replay_policies").set_value(["befifo", "qssf", "pbf"]).run()
    assert not at.exception
    assert plotly(at._tree)


def test_W4_4_prediction_accuracy(lab):
    n = within = under = 0
    for f in glob.glob(os.path.join(FAIR_DIR, "sched_pbf_r18_seed*.csv")):
        for r in read_csv(f):
            ratio = float(r["pred_s"]) / (float(r["end_s"]) - float(r["start_s"]))
            n += 1
            within += 0.5 <= ratio <= 2
            under += ratio < 0.5
    assert (n, within, under) == (300, 239, 51)
    t = page_text(lab)
    assert f"{100 * within / n:.1f}" in t   # 79.7
    assert f"{100 * under / n:.1f}" in t    # 17.0


def test_W4_5_machine_slowdown_note(lab):
    t = page_text(lab).lower()
    assert "slow" in t
    assert re.search(r"must not be (compared|merged)|not be compared|not comparable|cannot be compared", t)


def test_W4_6_first_run_section(lab):
    t = page_text(lab)
    assert "Not fair (first lab run)" in t
    assert "profiled" in t.lower()
    vals = []
    for df in tables(lab._tree):
        vals += df_numbers(df)
    for pid, v in FIRST_RUN_JCT.items():
        assert has_value(vals, v), (pid, v)
