# Page 1: Home (W1.1-W1.4, D12). Numbers come only from core.facts (WG1).
import streamlit as st

from core import facts
from ui import components as ui

T = ui.texts()
with st.container(key="page"):
    st.title("GPU cluster scheduling simulator")
    with st.container(key="problem"):
        st.markdown("Deep-learning jobs wait in a queue for shared GPUs, and the gang rule holds: "
                    f"{T['GANG_RULE']}. The scheduler decides which job starts next, and that choice changes how "
                    "long every job waits. This project compares scheduling policies in a simulator, on a real "
                    "cluster trace and on real GPUs.")
    st.page_link("pages/schedulers.py", label="See how each scheduler works", icon=":material/play_circle:")

    with ui.highlight("fair", "measured", ["FAIR_SCOPE"], "Main measured result"):
        st.markdown(facts.get("FAIR_PBF_VS_BE").text)
    with ui.card("helios", "helios", ["HELIOS_LIMIT"], "Result on the Helios trace"):
        st.markdown(facts.get(ui.HELIOS_WINS).text)
    with st.container(key="note_conclusion"):
        st.markdown(f"**Conclusion: open.** Two results point in opposite directions: "
                    f"{T['CONCLUSION_OPEN']}. {T['HYPOTHESIS']}")

    a, b, c = st.container(key="section_nav").columns(3)
    with a, st.container(key="nav_schedulers"):
        st.markdown("**How schedulers work**: step through each policy on a small example.")
        st.page_link("pages/schedulers.py", label="Open", icon=":material/arrow_forward:")
    with b, st.container(key="nav_lab"):
        st.markdown("**Lab results**: the fair rerun on real GPUs, then the first lab run.")
        st.page_link("pages/lab.py", label="Open", icon=":material/arrow_forward:")
    with c, st.container(key="nav_findings"):
        st.markdown("**Findings and limits**: what the project can and cannot claim. Coming in phase two.")
