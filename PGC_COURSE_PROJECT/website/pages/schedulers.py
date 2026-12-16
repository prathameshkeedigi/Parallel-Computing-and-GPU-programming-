# Page 2: How schedulers work (W2.1-W2.6, A1-A9, WG8). Simulated example only.
import streamlit as st

from core import sim_runner as S, tables
from core.frames import records_from_result
from core.policies import POLICIES
from ui import components as ui

E, JOBS = S.EXAMPLE, S.example_jobs()
N_GPUS = E["servers"] * E["gpus_per_server"]


def recs(p, online=True):
    return records_from_result(S.run_example(p, online), JOBS, E["gpus_per_server"])


with st.container(key="page"):
    st.title("How the schedulers work")
    with ui.card("example", "simulated", ["EXAMPLE_LIMIT"], "The example"):
        st.markdown(f"{len(JOBS)} jobs share {E['servers']} server with {E['gpus_per_server']} GPUs. "
                    "Every policy below runs the same jobs.")
        ui.table(tables.example_table(), "example")

    upper = st.toggle("Show the upper bound (SJF and EASY backfill given the true runtime)", key="upper_bound")
    tabs = st.tabs([POLICIES[p].name for p in tables.SIX] + ["Compare"])
    for tab, p in zip(tabs, tables.SIX):
        exact = upper and p in ("sjf", "backfill")          # online flag changes only SJF and backfill
        with tab:
            st.markdown(POLICIES[p].rule)
            if exact:
                st.markdown("Upper-bound mode: the true runtime replaces the prediction in this rule.")
            st.markdown("Runtime information used: " + ("true runtime" if exact else POLICIES[p].runtime_info))
            ui.label("upper_bound" if exact else "simulated", p)
            ui.animation(p, [(recs(p, not exact), p)], not exact, N_GPUS)
    with tabs[-1]:
        name = {p: POLICIES[p].name for p in tables.SIX}.get
        x, y = st.columns(2)
        a = x.selectbox("First policy", tables.SIX, format_func=name, key="cmp_a")
        b = y.selectbox("Second policy", tables.SIX, index=tables.SIX.index("pbf"), format_func=name, key="cmp_b")
        st.markdown("Runtime information used: predicted (SJF and EASY backfill), none (FIFO, BestEffortFIFO).")
        ui.label("simulated", "compare")
        ui.animation("compare", [(recs(a), a), (recs(b), b)], True, N_GPUS)

    with ui.card("summary", "simulated", ["EXAMPLE_LIMIT"], "Summary of the example"):
        ui.table(tables.example_summary(), "summary")
    if upper:
        with ui.card("upper_bound", "upper_bound", ["EXAMPLE_LIMIT"], "Upper bound (not ranked with the table above)"):
            ui.table(tables.example_upper_bound(), "upper_bound")
