"""Entry point (D18): page config, shared CSS (D17), navigation."""
import streamlit as st

from design import tokens

st.set_page_config(page_title="GPU cluster scheduling simulator", page_icon=":material/memory:", layout="wide")
st.html(tokens.css())
st.navigation([
    st.Page("pages/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("pages/schedulers.py", title="How schedulers work", icon=":material/play_circle:"),
    st.Page("pages/lab.py", title="Lab results", icon=":material/memory:"),
]).run()
