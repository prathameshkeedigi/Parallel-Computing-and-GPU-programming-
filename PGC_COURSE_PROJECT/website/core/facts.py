"""Facts registry (WG2, DESIGN_WEB section 4): every number shown in a sentence comes from here."""
from dataclasses import dataclass
from functools import cache

import pandas as pd

from core import loaders as L

FAIR_POL, FIRST_POL = ("befifo", "qssf", "pbf"), ("fifo", "sjf", "backfill", "pbf")
SEEDS_FAIR, SEEDS_FIRST = range(1, 11), range(1, 4)
METRICS = ("avg_jct_s", "avg_wait_2gpu_s", "max_wait_s", "makespan_s")
PAIRS = "lab_dual/results_fair/fair_pairs.csv"


@dataclass(frozen=True)
class Fact:
    value: object
    text: str    # sentence fragment for pages
    source: str  # data-set file(s)
    label: str   # evidence label id (design.tokens.LABELS)


def _pair(a, b):
    """Row of fair_pairs for (a, b); b is the second policy, so b_lower counts b's wins."""
    r = L.fair_pairs().set_index(["a", "b"]).loc[(a, b)]
    return {"b_lower": int(r.b_lower), "a_lower": int(r.a_lower), "ties": int(r.ties),
            "p": float(r.sign_test_p), "verdict": r.verdict, "preregistered": r.question == "yes"}


def _fair_pbf_vs_be():
    r = _pair("befifo", "pbf")
    v = {"pbf_lower": r["b_lower"], "other_lower": r["a_lower"], "ties": r["ties"], "p": r["p"],
         "verdict": r["verdict"], "preregistered": r["preregistered"]}
    n = v["pbf_lower"] + v["other_lower"] + v["ties"]
    return Fact(v, f"lower avg JCT on {v['pbf_lower']} of {n} seeds (sign test p = {v['p']})", PAIRS, "measured")


def _fair_pbf_vs_qssf():
    r = _pair("qssf", "pbf")
    v = {"pbf_lower": r["b_lower"], "other_lower": r["a_lower"], "ties": r["ties"], "p": r["p"],
         "verdict": r["verdict"], "preregistered": r["preregistered"]}
    return Fact(v, f"PBF lower on {v['pbf_lower']} seeds, QSSF lower on {v['other_lower']} "
                   f"(p = {v['p']}): {v['verdict']}", PAIRS, "measured")


def _fair_qssf_vs_be():
    r = _pair("befifo", "qssf")
    v = {"qssf_lower": r["b_lower"], "other_lower": r["a_lower"], "p": r["p"], "preregistered": r["preregistered"]}
    return Fact(v, f"QSSF lower than BestEffortFIFO on {v['qssf_lower']} of {v['qssf_lower'] + v['other_lower']} "
                   f"seeds (p = {v['p']}), not pre-registered", PAIRS, "measured")


def _fair_means():
    df = L.fair_summary()
    v = {p: {m: round(float(df[df.policy == p][m].mean()), 2) for m in METRICS} for p in FAIR_POL}
    return Fact(v, "mean of 10 seeds", "lab_dual/results_fair/fair_summary.csv", "measured")


def _pred_acc():
    d = pd.concat([L.sched("fair", "pbf", s) for s in SEEDS_FAIR])
    ratio = d.pred_s / (d.end_s - d.start_s)          # predicted / actual run time
    n = len(ratio)
    v = {"within_2x_pct": round(100 * float(ratio.between(0.5, 2).mean()), 1),
         "under_half_pct": round(100 * float((ratio < 0.5).mean()), 1), "n": n}
    return Fact(v, f"{v['within_2x_pct']} % of PBF predictions within 2× of the actual run time, "
                   f"{v['under_half_pct']} % under half (n = {n} jobs)",
                "results_fair_seeds1-10/sched_pbf_r18_seed*.csv", "measured")


def _slowdown_range(run, pols, seeds):
    """DS5: mean (end - start) / est per policy and ngpu; returns (min, max) over those means."""
    means = []
    for p in pols:
        d = pd.concat([L.sched(run, p, s) for s in seeds])
        means += [round(float(((g.end_s - g.start_s) / g.est_s).mean()), 2) for _, g in d.groupby("ngpu")]
    return min(means), max(means)


def _slowdown():
    v = {"fair": _slowdown_range("fair", FAIR_POL, SEEDS_FAIR),
         "first": _slowdown_range("first", FIRST_POL, SEEDS_FIRST)}
    (f0, f1), (s0, s1) = v["fair"], v["first"]
    return Fact(v, f"jobs took {f0:.2f}–{f1:.2f}× their profiled time in the fair rerun, against "
                   f"{s0:.2f}–{s1:.2f}× in the first run", "sched_*.csv of both lab runs", "measured")


def _first_means():
    v = {}
    for p in FIRST_POL:
        runs = [L.sched("first", p, s) for s in SEEDS_FIRST]
        v[p] = {"avg_jct_s": round(sum(float(d.jct_s.mean()) for d in runs) / len(runs), 2),
                "avg_wait_2gpu_s": round(sum(float(d[d.ngpu == 2].wait_s.mean()) for d in runs) / len(runs), 2)}
    return Fact(v, "mean of 3 seeds", "lab_dual/results_dual/sched_*_seed*.csv", "not_fair")


def _e14_wins():
    d = L.e14_results().pivot(index="test_month", columns="run", values="avg_jct_s")
    wins = int((d["Kueue-style BestEffortFIFO"] < d["PBF"]).sum())
    v = {"wins": wins, "months": len(d)}
    return Fact(v, f"Kueue-style BestEffortFIFO had lower avg JCT than PBF in {wins} of {len(d)} test months",
                "simulator/e14_results.csv", "helios")


def _e14_diff():
    s = L.e14_stats()
    r = s[(s.A == "pbf") & (s.B == "befifo") & s.scope.str.startswith("all")].iloc[0]
    v = {"diff_s": int(r.mean_diff_s), "lo_s": int(r.ci95_lo_s), "hi_s": int(r.ci95_hi_s),
         "vc_pbf": int(r.vc_wins_A), "vc_be": int(r.vc_wins_B)}
    return Fact(v, f"PBF minus BestEffortFIFO: +{v['diff_s']:,} s (95 % interval +{v['lo_s']:,} to "
                   f"+{v['hi_s']:,}); VC-months won {v['vc_pbf']} against {v['vc_be']}",
                "simulator/e14_stats.csv", "helios")


def _fair_extra():
    d = L.fair_summary().pivot(index="seed", columns="policy")
    v = {"be_lower_makespan": int((d.makespan_s.befifo < d.makespan_s.pbf).sum()),
         "be_lower_max_wait": int((d.max_wait_s.befifo < d.max_wait_s.pbf).sum()), "seeds": len(d)}
    return Fact(v, f"BestEffortFIFO had lower makespan than PBF on {v['be_lower_makespan']} of {v['seeds']} seeds "
                   f"and lower max wait on {v['be_lower_max_wait']} of {v['seeds']}",
                "lab_dual/results_fair/fair_summary.csv", "measured")


def _fair_setup():
    s = L.fair_summary()
    v = {"runs": len(s), "minutes": L.run_log_minutes()}
    return Fact(v, f"{v['runs']} runs ({s.policy.nunique()} policies × {s.seed.nunique()} seeds), {v['minutes']} min",
                "lab_dual/results_fair/fair_summary.csv, results_fair_seeds1-10/run_log.txt", "measured")


_BUILD = {"FAIR_PBF_VS_BE": _fair_pbf_vs_be, "FAIR_PBF_VS_QSSF": _fair_pbf_vs_qssf,
          "FAIR_QSSF_VS_BE": _fair_qssf_vs_be, "FAIR_MEANS": _fair_means, "LAB_PRED_ACC": _pred_acc,
          "LAB_SLOWDOWN": _slowdown, "FIRST_RUN_MEANS": _first_means, "HELIOS_E14_BE_WINS": _e14_wins,
          "HELIOS_E14_DIFF": _e14_diff,
          "FAIR_EXTRA": _fair_extra, "FAIR_SETUP": _fair_setup}
IDS = tuple(_BUILD)


@cache
def get(fid):
    return _BUILD[fid]()
