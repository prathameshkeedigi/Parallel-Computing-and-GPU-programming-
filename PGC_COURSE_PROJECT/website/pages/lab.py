# Page 4: Lab results (W4.1-W4.6, WG7, WG8). Fair rerun first; the first run after it, labelled not fair.
import streamlit as st

from core import facts, figures, loaders, tables
from core.frames import records_from_sched
from core.policies import POLICIES
from ui import components as ui

T = ui.texts()
LAB_GPUS = 2                                                        # the lab machine (FAIR_HW)
name = {p: POLICIES[p].name for p in tables.FAIR}.get

with st.container(key="page"):
    st.title("Lab results on real GPUs")
    st.markdown("The fair rerun comes first. The first lab run follows; it is not compared with the fair rerun.")

    with ui.card("fair_setup", "measured", ["FAIR_SCOPE"], "Fair rerun: setup"):
        st.markdown(facts.get("FAIR_SETUP").text)
        st.markdown(T["FAIR_HW"])
        st.markdown(T["FAIR_FAIRNESS"])
    with ui.card("fair_verdicts", "measured", ["FAIR_SCOPE"], "Pre-registered questions"):
        st.markdown(f"Rule: {T['FAIR_RULE']}.")
        ui.table(tables.fair_verdicts(), "fair_verdicts")
    with ui.card("fair_extra", "measured", ["FAIR_SCOPE"], "Extra results"):
        st.markdown("These comparisons were not pre-registered.")
        st.markdown(facts.get("FAIR_EXTRA").text + ".")
        st.markdown(facts.get("FAIR_QSSF_VS_BE").text)
    with ui.card("fair_means", "measured", ["FAIR_SCOPE"], "Mean over all seeds"):
        means = tables.fair_means()
        ui.table(means, "fair_means")
        st.plotly_chart(figures.means_bar(means), config=ui.CHART, theme=None)
    with ui.card("fair_seeds", "measured", ["FAIR_SCOPE"], "Every seed"):
        with st.expander("Per-seed table"):
            ui.table(tables.fair_per_seed(), "fair_seeds")
    with ui.card("replay", "measured", ["FAIR_SCOPE"], "Replay a measured run"):
        seed = st.selectbox("Seed", sorted(int(s) for s in loaders.fair_summary().seed.unique()), key="replay_seed")
        pols = st.multiselect("Policies (up to three)", tables.FAIR, default=list(tables.FAIR), format_func=name,
                              max_selections=len(tables.FAIR), key="replay_policies")
        if pols:
            ui.animation("replay", [(records_from_sched(loaders.sched("fair", p, seed)), p) for p in pols],
                         True, LAB_GPUS)
        else:
            st.info("Choose at least one policy.")
    with ui.card("fair_limits", "measured", ["FAIR_LIMITS", "LAB_PRED_ACC", "LAB_SLOWDOWN", "SLOWDOWN_RULE"],
                 "Limits of the fair rerun"):
        st.markdown(f"{T['SLOWDOWN_NOTE']}: {facts.get('LAB_SLOWDOWN').text}. Cause: Not captured. "
                    f"{T['SLOWDOWN_SAME']}, so the comparison inside the fair rerun holds.")

    with st.container(key="section_first"), ui.card("first", "not_fair", ["SLOWDOWN_RULE"], "First lab run"):
        st.markdown(f"Not a fair comparison: {T['FIRST_REASON']}. The rows keep a fixed order and are not ranked.")
        ui.table(tables.first_means(), "first")
