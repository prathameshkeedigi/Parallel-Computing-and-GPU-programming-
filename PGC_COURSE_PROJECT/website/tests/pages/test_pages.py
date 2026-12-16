"""Page tests (AppTest): pages 1, 2, 4. W1.x, W2.x, W4.x, WG3-WG6, D12, D13, D18, A7."""
import ast
import os
import re
import pytest
from apptools import PAGES, blocks, run, text
from helpers import ROOT, WEB
from core import facts, loaders
from core.policies import POLICIES
from design.tokens import LABELS

T = dict(zip(loaders.texts().id, loaders.texts().text))
SIX = ("fifo", "sjf", "backfill", "qssf", "pbf", "befifo")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"\*\*|`", "", s))


def has(node, s):
    return norm(s) in norm(text(node))


@pytest.fixture(scope="module")
def home():
    return run()


@pytest.fixture(scope="module")
def sched():
    return run("pages/schedulers.py")


@pytest.fixture(scope="module")
def lab():
    return run("pages/lab.py")


# ---------- page 1 ----------
def test_W1_1_problem_in_at_most_three_sentences(home):
    p = text(blocks(home, "problem")["problem"])
    assert 1 <= len(re.findall(r"[.!?](\s|$)", p)) <= 3 and "GPU" in p and norm(T["GANG_RULE"]) in norm(p)  # gang rule


def test_W1_2_D12_one_highlight_with_the_fair_result(home):
    hl = blocks(home, "highlight")
    assert len(hl) == 1
    (b,) = hl.values()
    assert has(b, facts.get("FAIR_PBF_VS_BE").text) and has(b, LABELS["measured"][0])


def test_W1_3_helios_result_and_open_conclusion(home):
    c = blocks(home, "card_")
    assert has(c["card_helios"], facts.get("HELIOS_E14_BE_WINS").text) and has(c["card_helios"], LABELS["helios"][0])
    assert has(blocks(home, "note_conclusion")["note_conclusion"], T["CONCLUSION_OPEN"])   # a note, not a result


def test_W1_4_cards_link_to_pages_two_four_seven(home):
    links = {p.proto.page for p in home.get("page_link")}
    assert {"schedulers", "lab"} <= links
    assert has(blocks(home, "nav_findings")["nav_findings"], "Findings and limits")     # page 7: phase 2


# ---------- page 2 ----------
def test_W2_1_one_tab_per_policy_plus_compare_with_the_rule(sched):
    labels = [t.label for t in sched.tabs]
    assert labels == [POLICIES[p].name for p in SIX] + ["Compare"]
    for t, p in zip(sched.tabs, SIX):
        assert has(t, POLICIES[p].rule)


def test_W2_2_A7_each_tab_has_an_animation_and_steps_without_play(sched):
    assert len(sched.get("plotly_chart")) >= 7
    first = text(blocks(sched, "caption_fifo")["caption_fifo"])
    sched.button(key="next_fifo").click().run()
    assert text(blocks(sched, "caption_fifo")["caption_fifo"]) != first
    sched.button(key="prev_fifo").click().run()
    assert text(blocks(sched, "caption_fifo")["caption_fifo"]) == first


def test_W2_3_runtime_information_per_policy(sched):
    info = {"fifo": "none", "befifo": "none", "sjf": "predicted", "backfill": "predicted", "qssf": "predicted",
            "pbf": "predicted"}
    for t, p in zip(sched.tabs, SIX):
        assert has(t, f"Runtime information used: {info[p]}")
    at = run("pages/schedulers.py")
    at.toggle(key="upper_bound").set_value(True).run()
    for t, p in zip(at.tabs, SIX):
        assert has(t, LABELS["upper_bound"][0]) == (p in ("sjf", "backfill"))


def test_W2_5_WG8_summary_table_and_separate_upper_bound_table(sched):
    s = blocks(sched, "card_summary")["card_summary"]
    assert has(s, LABELS["simulated"][0]) and has(s, "PBF (ours)")
    assert not blocks(sched, "card_upper_bound")
    at = run("pages/schedulers.py")
    at.toggle(key="upper_bound").set_value(True).run()
    assert has(blocks(at, "card_upper_bound")["card_upper_bound"], LABELS["upper_bound"][0])


# ---------- page 4 ----------
def test_W4_1_fair_rerun_first_with_verdicts_rule_and_means(lab):
    keys = list(blocks(lab, "card_"))
    assert keys.index("card_fair_verdicts") < keys.index("card_first")
    v = blocks(lab, "card_fair_verdicts")["card_fair_verdicts"]
    assert has(v, T["FAIR_RULE"]) and has(v, "pbf wins")
    assert has(blocks(lab, "card_fair_means")["card_fair_means"], "42.46")
    assert has(blocks(lab, "card_fair_setup")["card_fair_setup"], T["FAIR_HW"])


def test_W4_2_extra_results_marked_not_preregistered(lab):
    b = blocks(lab, "card_fair_extra")["card_fair_extra"]
    assert has(b, "not pre-registered") and has(b, facts.get("FAIR_QSSF_VS_BE").text)


def test_W4_3_measured_replay_of_chosen_seed_and_policies(lab):
    at = run("pages/lab.py")
    at.selectbox(key="replay_seed").set_value(3).run()
    at.multiselect(key="replay_policies").set_value(["qssf", "pbf"]).run()
    assert not at.exception and has(blocks(at, "card_replay")["card_replay"], LABELS["measured"][0])


def test_W4_4_W4_5_WG6_accuracy_and_slowdown_in_the_limits_block(lab):
    b = blocks(lab, "card_fair_limits")["card_fair_limits"]
    for s in (facts.get("LAB_PRED_ACC").text, facts.get("LAB_SLOWDOWN").text, T["SLOWDOWN_RULE"], T["FAIR_LIMITS"],
              T["SLOWDOWN_NOTE"], T["SLOWDOWN_SAME"], "Cause: Not captured"):
        assert has(b, s)


def test_W4_6_first_run_separate_and_labelled_not_fair(lab):
    b = blocks(lab, "card_first")["card_first"]
    assert has(b, LABELS["not_fair"][0]) and has(b, T["FIRST_REASON"])


# ---------- all pages ----------
@pytest.mark.parametrize("page", PAGES)
def test_WG5_D13_every_result_block_has_one_label_in_words_and_icon(page):
    at = run(page if page != PAGES[0] else None)
    res = {**blocks(at, "card_"), **blocks(at, "highlight")}
    assert res
    for k, b in res.items():
        labels = blocks_in(b, "label_")
        assert len(labels) == 1, k
        t = text(labels[0])
        assert ":material/" in t and any(w in t for w, *_ in LABELS.values()), k


@pytest.mark.parametrize("page", PAGES)
def test_WG6_every_result_block_shows_its_limits(page):
    at = run(page if page != PAGES[0] else None)
    for k, b in {**blocks(at, "card_"), **blocks(at, "highlight")}.items():
        assert "Limits:" in text(b) and any(norm(s) in norm(text(b)) for s in T.values()), k


def blocks_in(node, prefix):
    from apptools import key_of, walk
    return [b for b in walk(node) if (k := key_of(b)) and k.startswith(prefix)]


@pytest.mark.parametrize("page", PAGES)
def test_D12_at_most_one_highlight(page):
    assert len(blocks(run(page if page != PAGES[0] else None), "highlight")) <= 1


def test_D18_every_page_has_title_and_icon():
    tree = ast.parse((WEB / "app.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "Page"]
    assert len(calls) == 3 and all({"title", "icon"} <= {k.arg for k in c.keywords} for c in calls)
    assert any(getattr(n.func, "attr", "") == "set_page_config" for n in ast.walk(tree) if isinstance(n, ast.Call))


def snapshot():
    skip = {"test_logs", "__pycache__", ".pytest_cache"}
    out = {}
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in skip and not x.startswith(".git")]
        for f in files:
            p = os.path.join(d, f)
            s = os.stat(p)
            out[p] = (s.st_size, s.st_mtime_ns)
    return out


def test_WG4_running_every_page_writes_no_file():
    before = snapshot()
    for p in PAGES:
        run(p if p != PAGES[0] else None)
    assert snapshot() == before
