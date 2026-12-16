"""Shared page parts (DESIGN_WEB 5): evidence label (WG5), limits line (WG6), card, highlight (D12),
number table (D11), stepped animation (A1-A9). Pages build only from these."""
from contextlib import contextmanager

import streamlit as st

from core import facts, figures, loaders, tables
from core.captions import captions, fmt
from core.frames import event_times
from core.policies import POLICIES
from design.tokens import CODE_FONT, LABELS

CODE_COLS = ("Job", "Seed")             # D5
CHART = {"displayModeBar": False}     # D7: Plotly's toolbar icons are 24 x 22; theme=None keeps 14 px text (D4)

HELIOS_WINS = "HELIOS_E14_BE_WINS"     # fact id with digits; kept here because page strings carry no digits (WG1)


@st.cache_data
def texts():
    d = loaders.texts()
    return dict(zip(d.id, d.text))


def _text(tid):
    return texts().get(tid) or facts.get(tid).text


def label(lid, where):
    words, icon, *_ = LABELS[lid]
    with st.container(key=f"label_{lid}_{where}", width="content"):
        st.markdown(f"{icon} {words}")


def limits(*ids):
    st.caption(":material/info: Limits: " + "; ".join(_text(i) for i in ids))


@contextmanager
def card(where, lid, limit_ids, title=None, kind="card"):
    with st.container(key=f"{kind}_{where}"):
        if title:
            st.subheader(title)
        label(lid, where)
        yield
        limits(*limit_ids)


def highlight(where, lid, limit_ids, title=None):
    return card(where, lid, limit_ids, title, kind="highlight")


def table(df, where):
    num = list(df.select_dtypes("number").columns)
    sty = (df.style.hide(axis="index").format(precision=2, subset=num).format(df.attrs.get("fmt", {}))
           .set_properties(subset=num, **{"text-align": "right"})
           .set_properties(subset=[c for c in CODE_COLS if c in df], **{"font-family": CODE_FONT}))
    with st.container(key=f"numtable_{where}"):
        st.table(sty)


def _move(k, d, n):
    st.session_state[k] = min(max(st.session_state.get(k, 0) + d, 0), n - 1)


def animation(where, runs, online, n_gpus):
    """runs = [(records, policy id), ...]; one run -> queue + GPUs + timeline, more -> one row per run (W2.4)."""
    times, k = event_times(*[r for r, _ in runs]), f"step_{where}"
    i = min(st.session_state.get(k, 0), len(times) - 1)
    bar = st.container(horizontal=True)
    bar.button("Previous", icon=":material/chevron_left:", key=f"prev_{where}", disabled=i == 0,
             on_click=_move, args=(k, -1, len(times)))
    bar.button("Next", icon=":material/chevron_right:", key=f"next_{where}", disabled=i == len(times) - 1,
             on_click=_move, args=(k, 1, len(times)))
    fig = (figures.animation(runs[0][0], runs[0][1], online, n_gpus, at=i) if len(runs) == 1
           else figures.compare(runs, online, n_gpus, at=i))
    st.plotly_chart(fig, config=CHART, theme=None)
    t = times[i]
    with st.container(key=f"caption_{where}"):
        st.markdown(f"**t = {fmt(t)} s**")
        for r, p in runs:
            who = f"{POLICIES[p].name}: " if len(runs) > 1 else ""
            for line in captions(r, p, online).get(t, []):
                st.markdown(f"- {who}{line}")
    with st.expander("Table view"):
        for r, p in runs:
            st.markdown(f"**{POLICIES[p].name}**")
            table(tables.records_table(r, ""), f"{where}_{p}")
