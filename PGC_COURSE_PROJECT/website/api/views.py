# Page content (DESIGN_WEB 12.2). Port of pages/*.py: every sentence on screen lives here (S2); numbers come only
# from core (WG1), so string constants in this file carry no digits (test_scan).
from functools import lru_cache

from api import blocks as B
from core import facts, figures, loaders, tables
from core import sim_runner as S
from core.frames import records_from_result, records_from_sched
from core.policies import POLICIES

SITE = "GPU cluster scheduling simulator"
E, JOBS = S.EXAMPLE, S.example_jobs()
N_GPUS = E["servers"] * E["gpus_per_server"]
LAB_GPUS = 2                                 # the lab machine (FAIR_HW)


def name(p):
    return POLICIES[p].name


def _recs(p, online=True):
    return records_from_result(S.run_example(p, online), JOBS, E["gpus_per_server"])


@lru_cache(maxsize=None)
def home():
    T = B.text
    return {
        "doc_title": SITE,
        "title": SITE,
        "problem": B.para("Deep-learning jobs wait in a queue for shared GPUs, and the gang rule holds: "
                          f"{T('GANG_RULE')}. The scheduler decides which job starts next, and that choice changes "
                          "how long every job waits. This project compares scheduling policies in a simulator, on a "
                          "real cluster trace and on real GPUs."),
        "link": {"to": "/schedulers", "text": "See how each scheduler works"},
        "cards": [
            B.card("fair", "measured", ["FAIR_SCOPE"], "Main measured result",
                   [B.para(facts.get("FAIR_PBF_VS_BE").text)], kind="highlight"),
            B.card("helios", "helios", ["HELIOS_LIMIT"], "Result on the Helios trace",
                   [B.para(facts.get(B.HELIOS_WINS).text)]),
            B.note("conclusion", [B.para(f"Two results point in opposite directions: {T('CONCLUSION_OPEN')}. "
                                         f"{T('HYPOTHESIS')}", lead="Conclusion: open.")]),
        ],
        "nav": [
            {"to": "/schedulers", "title": "How schedulers work",
             "text": "Step through each policy on a small example."},
            {"to": "/lab", "title": "Lab results", "text": "The fair rerun on real GPUs, then the first lab run."},
            {"to": None, "title": "Findings and limits",
             "text": "What the project can and cannot claim. Coming in phase two."},
        ],
    }


@lru_cache(maxsize=None)
def schedulers(upper):
    tabs = []
    for p in tables.SIX:
        exact = upper and p in ("sjf", "backfill")          # the online flag changes only SJF and backfill
        tabs.append({
            "id": p, "name": name(p), "rule": POLICIES[p].rule,
            "notes": ["Upper-bound mode: the true runtime replaces the prediction in this rule."] if exact else [],
            "runtime": "Runtime information used: " + ("true runtime" if exact else POLICIES[p].runtime_info),
            "label": B.label("upper_bound" if exact else "simulated"),
            "animation": B.animation(p, [(_recs(p, not exact), p)], not exact, N_GPUS),
        })
    cards = [B.card("summary", "simulated", ["EXAMPLE_LIMIT"], "Summary of the example",
                    tables_=[B.table(tables.example_summary(), "summary")])]
    if upper:
        cards.append(B.card("upper_bound", "upper_bound", ["EXAMPLE_LIMIT"],
                            "Upper bound (not ranked with the table above)",
                            tables_=[B.table(tables.example_upper_bound(), "upper_bound")]))
    return {
        "doc_title": f"How the schedulers work · {SITE}",
        "title": "How the schedulers work",
        "example": B.card("example", "simulated", ["EXAMPLE_LIMIT"], "The example",
                          [B.para(f"{len(JOBS)} jobs share {E['servers']} server with {E['gpus_per_server']} GPUs. "
                                  "Every policy below runs the same jobs.")],
                          [B.table(tables.example_table(), "example")]),
        "toggle": "Show the upper bound (SJF and EASY backfill given the true runtime)",
        "tabs": tabs,
        "compare": {"name": "Compare", "policies": [{"id": p, "name": name(p)} for p in tables.SIX],
                    "a": tables.SIX[0], "b": "pbf", "first": "First policy", "second": "Second policy",
                    "runtime": "Runtime information used: predicted (SJF and EASY backfill), none (FIFO, "
                               "BestEffortFIFO).",
                    "label": B.label("simulated")},
        "cards": cards,
    }


@lru_cache(maxsize=None)
def compare(a, b):
    return B.animation("compare", [(_recs(a), a), (_recs(b), b)], True, N_GPUS)


def seeds():
    return sorted(int(s) for s in loaders.fair_summary().seed.unique())


@lru_cache(maxsize=None)
def lab():
    T = B.text
    means = tables.fair_means()
    lim = ["FAIR_SCOPE"]
    return {
        "doc_title": f"Lab results on real GPUs · {SITE}",
        "title": "Lab results on real GPUs",
        "intro": "The fair rerun comes first. The first lab run follows; it is not compared with the fair rerun.",
        "cards": [
            B.card("fair_setup", "measured", lim, "Fair rerun: setup",
                   [B.para(facts.get("FAIR_SETUP").text), B.para(T("FAIR_HW")), B.para(T("FAIR_FAIRNESS"))]),
            B.card("fair_verdicts", "measured", lim, "Pre-registered questions", [B.para(f"Rule: {T('FAIR_RULE')}.")],
                   [B.table(tables.fair_verdicts(), "fair_verdicts")]),
            B.card("fair_extra", "measured", lim, "Extra results",
                   [B.para("These comparisons were not pre-registered."), B.para(facts.get("FAIR_EXTRA").text + "."),
                    B.para(facts.get("FAIR_QSSF_VS_BE").text)]),
            B.card("fair_means", "measured", lim, "Mean over all seeds", tables_=[B.table(means, "fair_means")],
                   chart=B.plotly(figures.means_bar(means))),
            B.card("fair_seeds", "measured", lim, "Every seed",
                   tables_=[B.table(tables.fair_per_seed(), "fair_seeds")]),
            B.card("replay", "measured", lim, "Replay a measured run"),
            B.card("fair_limits", "measured", ["FAIR_LIMITS", "LAB_PRED_ACC", "LAB_SLOWDOWN", "SLOWDOWN_RULE"],
                   "Limits of the fair rerun",
                   [B.para(f"{T('SLOWDOWN_NOTE')}: {facts.get('LAB_SLOWDOWN').text}. Cause: Not captured. "
                           f"{T('SLOWDOWN_SAME')}, so the comparison inside the fair rerun holds.")]),
        ],
        "replay": {"seeds": seeds(), "policies": [{"id": p, "name": name(p)} for p in tables.FAIR],
                   "default": list(tables.FAIR), "max": len(tables.FAIR), "seed_label": "Seed",
                   "policy_label": "Policies (up to three)", "empty": "Choose at least one policy."},
        "first": B.card("first", "not_fair", ["SLOWDOWN_RULE"], "First lab run",
                        [B.para(f"Not a fair comparison: {T('FIRST_REASON')}. The rows keep a fixed order and are "
                                "not ranked.")], [B.table(tables.first_means(), "first")]),
    }


@lru_cache(maxsize=None)
def replay(seed, policies):
    return B.animation("replay", [(records_from_sched(loaders.sched("fair", p, seed)), p) for p in policies],
                       True, LAB_GPUS)


NAV = [{"to": "/", "text": "Simulator"}, {"to": "/results", "text": "Results"}]


@lru_cache(maxsize=None)
def simulator():
    # Simulator page words (REQUIREMENTS_WEB S2, V1): every word on screen comes from the API.
    return {
        "doc_title": f"Simulator · {SITE}", "site": SITE, "nav": NAV, "title": "Scheduling simulator",
        "intro": ("Choose a cluster and a scheduling policy, add jobs, then play the schedule. Every change re-runs "
                  "the project's simulator (gpusim) on your jobs; this page only draws its result."),
        "label": B.label("simulated"),
        "words": {
            "setup": "Cluster and policy", "servers": "Servers", "gpus_per_server": "GPUs per server",
            "policy": "Policy", "jobs": "Jobs", "user": "User", "ngpu": "GPUs", "duration": "Run time (s)",
            "add": "Add job", "example": "Load example jobs", "clear": "Clear jobs", "play": "Play",
            "pause": "Pause", "step": "Step", "reset": "Reset", "speed": "Speed", "speed_unit": "×",
            "clock": "Time", "unit": "s", "cluster": "Schedule", "server": "Server", "gpu": "GPU", "idle": "idle",
            "queue": "Waiting", "running": "Running", "finished": "Finished", "upcoming": "Not arrived yet",
            "rejected": "Rejected", "none": "None", "empty": "No jobs yet. Add a job or load the example jobs.",
            "col_job": "Job", "col_user": "User", "col_gpus": "GPUs", "col_arrival": "Arrival (s)",
            "col_pred": "Predicted run time (s)", "col_dur": "True run time (s)", "col_start": "Start (s)",
            "col_end": "End (s)", "col_wait": "Wait (s)", "col_jct": "JCT (s)", "col_gpu_ids": "GPU ids",
            "col_reason": "Reason", "mean_jct": "Average JCT, all jobs (s)", "mean_wait": "Average wait, all jobs (s)",
            "pred_note": ("SJF, Backfill, QSSF and PBF order jobs by predicted run time. A prediction uses the "
                          "user's past jobs of the same size, else all past jobs of that size, else all past jobs; "
                          "past jobs start from the example history and grow as jobs finish."),
            "add_note": "A new job arrives at the current time.",
        },
    }
