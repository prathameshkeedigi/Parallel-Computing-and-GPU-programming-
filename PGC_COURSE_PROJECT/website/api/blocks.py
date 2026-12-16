"""Shared page parts as plain dicts (DESIGN_WEB 12.2): label (WG5), limits (WG6), card (D12), table (D3, D5),
animation (A1, A7, W2.4). Port of ui/components.py without Streamlit; React renders these shapes."""
import json
from functools import lru_cache

from core import facts, loaders, tables
from core import figures
from core.captions import captions, fmt
from core.frames import event_times
from core.policies import POLICIES
from design.tokens import LABELS

CODE_COLS = ("Job", "Seed")                     # D5: codes in the code font
HELIOS_WINS = "HELIOS_E14_BE_WINS"          # fact id with digits; kept out of views.py (WG1/S2 scan)


@lru_cache(maxsize=None)
def texts():
    d = loaders.texts()
    return dict(zip(d.id, d.text))


def text(tid):
    return texts().get(tid) or facts.get(tid).text


def para(t, lead=None):
    return {"lead": lead, "text": t}


def label(lid):
    return {"id": lid, "words": LABELS[lid][0]}


def limits(*ids):
    return "Limits: " + "; ".join(text(i) for i in ids)


def plotly(fig):
    return json.loads(fig.to_json())


def _cell(v, f):
    if f:
        return f.format(v)
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def table(df, key):
    """Numbers formatted here, never in the browser (S2): 2 decimals for floats, df.attrs["fmt"] overrides."""
    num = set(df.select_dtypes("number").columns)
    fmts = df.attrs.get("fmt", {})
    return {"key": key,
            "columns": [{"name": c, "numeric": c in num, "code": c in CODE_COLS} for c in df.columns],
            "rows": [[_cell(v, fmts.get(c)) for c, v in zip(df.columns, row)] for row in df.itertuples(index=False)]}


def card(key, lid, limit_ids, title=None, body=(), tables_=(), chart=None, kind="card"):
    return {"key": key, "kind": kind, "title": title, "label": label(lid) if lid else None,
            "body": list(body), "tables": list(tables_), "chart": chart,
            "limits": limits(*limit_ids) if limit_ids else None}


def note(key, body):
    return card(key, None, (), body=body, kind="note")


def animation(key, runs, online, n_gpus):
    """runs = [(records, policy id), ...]; one run -> queue + GPUs + timeline, more -> one row per run (W2.4)."""
    times = event_times(*[r for r, _ in runs])
    fig = (figures.animation(runs[0][0], runs[0][1], online, n_gpus) if len(runs) == 1
           else figures.compare(runs, online, n_gpus))
    caps = [captions(r, p, online) for r, p in runs]
    lines = [[(f"{POLICIES[p].name}: " if len(runs) > 1 else "") + line
              for (r, p), c in zip(runs, caps) for line in c.get(t, [])] for t in times]
    return {"key": key, "figure": plotly(fig), "times": [fmt(t) for t in times],
            "heads": [f"t = {fmt(t)} s" for t in times], "captions": lines,
            "tables": [{"title": POLICIES[p].name, "table": table(tables.records_table(r, ""), f"{key}_{p}")}
                       for r, p in runs]}
