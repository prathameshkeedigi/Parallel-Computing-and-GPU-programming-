"""Plotly figure builders (A1, A3, A7-A9, D15, D16, W2.4). Colours and motion come from design.tokens only."""
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.captions import fmt
from core.frames import event_times, state
from core.policies import POLICIES
from design.tokens import CODE_FONT, COLORS, FONT, MIN_FONT, MOTION

MAX_ANIMATED_JOBS = 60                                         # A9
KEY_LABEL = {"arrival": "Arrived (s)", "pred": "Predicted runtime (s)", "gputime": "GPU-time (s)"}


def _gantt(recs, t, policy, n_gpus):
    """Fixed segment list (one per job x GPU) so every frame has the same bars and Plotly can tween (A8)."""
    segs = [(r, g) for r in recs for g in r["gpus"]]
    width = [max(0.0, min(r["end"], t) - r["start"]) if r["start"] <= t else 0.0 for r, _ in segs]
    changed = [r["start"] == t or r["end"] == t for r, _ in segs]
    return go.Bar(orientation="h", base=[r["start"] for r, _ in segs], x=width, y=[f"GPU {g}" for _, g in segs],
                  text=[r["id"] if w > 0 else "" for (r, _), w in zip(segs, width)], textposition="inside",
                  insidetextanchor="middle", textfont={"color": COLORS["text_primary"], "family": CODE_FONT},
                  marker={"color": POLICIES[policy].color,
                          "line": {"width": [3 if c else 1 for c in changed],
                                   "color": [COLORS["text_primary"] if c else COLORS["bg_card"] for c in changed]}},
                  hovertext=[f"{r['id']}: {fmt(r['start'])}–{fmt(r['end'])} s" for r, _ in segs], hoverinfo="text",
                  showlegend=False)


def _table(header, cols):
    return go.Table(header={"values": header, "fill": {"color": COLORS["bg_subtle"]},
                            "font": {"color": COLORS["text_primary"]}, "align": "left"},
                    cells={"values": cols, "fill": {"color": COLORS["bg_card"]}, "align": "left",
                           "font": {"color": COLORS["text_primary"], "family": [CODE_FONT] + [FONT] * (len(cols) - 1)}})


def _panels(recs, t, policy, online, n_gpus):
    s = state(recs, t, policy, online, n_gpus)
    key = "pred" if POLICIES[policy].queue_key == "pred" and not online else POLICIES[policy].queue_key
    label = "True runtime (s)" if key == "pred" and not online else KEY_LABEL[key]
    from core.frames import sort_value
    q = s["queue"]
    return [_table(["Job", "GPUs", label], [[r["id"] for r in q], [r["ngpu"] for r in q],
                                           [fmt(sort_value(r, policy, online)) for r in q]]),
            _table(["GPU", "Running"], [[f"GPU {g}" for g in s["gpus"]], [j or "idle" for j in s["gpus"].values()]]),
            _gantt(recs, t, policy, n_gpus)]


def _now_line(t, yref="y domain", xref="x"):
    return {"type": "line", "x0": t, "x1": t, "y0": 0, "y1": 1, "xref": xref, "yref": yref,
            "line": {"color": COLORS["text_secondary"], "width": 1, "dash": "dot"}}


def _controls(fig, times, at):
    """Slider (step back / forward without Play, A7) and Play / Pause; no autoplay, no loop (A7, D16)."""
    fig.update_layout(
        sliders=[{"active": at, "currentvalue": {"prefix": "t = ", "suffix": " s"}, "pad": {"t": 40},
                  "steps": [{"label": fmt(t), "method": "animate",
                             "args": [[fmt(t)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True},
                                                 "transition": {"duration": 0}}]} for t in times]}],
        updatemenus=[{"type": "buttons", "direction": "left", "showactive": False, "x": 0, "y": -0.12,
                      "xanchor": "left", "yanchor": "top", "buttons": [
                          {"label": "Play", "method": "animate",
                           "args": [None, {"frame": {"duration": MOTION["frame_ms"], "redraw": True},
                                           "transition": {"duration": MOTION["transition_ms"],
                                                          "easing": MOTION["easing"]},
                                           "fromcurrent": True}]},
                          {"label": "Pause", "method": "animate",
                           "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False},
                                             "transition": {"duration": 0}}]}]}])


def _style(fig, x_max):
    fig.update_layout(showlegend=False, paper_bgcolor=COLORS["bg_card"], plot_bgcolor=COLORS["bg_card"],
                      template="none", font={"color": COLORS["text_primary"], "size": MIN_FONT, "family": FONT}, bargap=0.3, margin={"l": 16, "r": 16, "t": 64, "b": 96})
    fig.update_xaxes(range=[0, x_max * 1.02], title_text="Time (s)", gridcolor=COLORS["border"], zeroline=False)
    fig.update_yaxes(autorange="reversed", gridcolor=COLORS["border"])


def static(recs, policy, n_gpus):
    """A9: runs over the limit get the final Gantt chart, no frames."""
    end = max(r["end"] for r in recs)
    fig = go.Figure(_gantt(recs, end, policy, n_gpus))
    _style(fig, end)
    return fig


def animation(recs, policy, online, n_gpus, at=0):
    if len(recs) > MAX_ANIMATED_JOBS:
        return static(recs, policy, n_gpus)
    times = event_times(recs)
    frames = [go.Frame(name=fmt(t), data=_panels(recs, t, policy, online, n_gpus),
                       layout={"title": {"text": f"t = {fmt(t)} s"}, "shapes": [_now_line(t)]}) for t in times]
    fig = make_subplots(rows=2, cols=2, row_heights=[0.4, 0.6], vertical_spacing=0.12,
                        specs=[[{"type": "table"}, {"type": "table"}], [{"type": "xy", "colspan": 2}, None]],
                        subplot_titles=("Waiting queue (policy order)", "GPUs", "Timeline"))
    for i, tr in enumerate(frames[at].data):
        fig.add_trace(tr, row=1 if i < 2 else 2, col=2 if i == 1 else 1)
    fig.frames = frames
    fig.update_layout(title={"text": frames[at].layout.title.text}, shapes=[_now_line(times[at])])
    _controls(fig, times, at)
    _style(fig, times[-1])
    return fig


def compare(runs, online, n_gpus, at=0):
    """W2.4, W4.3: one figure, one Gantt row per run (1-3), one slider on the union of all event times."""
    times, n = event_times(*[r for r, _ in runs]), len(runs)
    ax = [("x", "y domain")] + [(f"x{i}", f"y{i} domain") for i in range(2, n + 1)]
    frames = [go.Frame(name=fmt(t), data=[_gantt(r, t, p, n_gpus) for r, p in runs],
                       layout={"title": {"text": f"t = {fmt(t)} s"},
                               "shapes": [_now_line(t, y, x) for x, y in ax]}) for t in times]
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[POLICIES[p].name for _, p in runs])
    for i, tr in enumerate(frames[at].data):
        fig.add_trace(tr, row=i + 1, col=1)
    fig.frames = frames
    fig.update_layout(title={"text": frames[at].layout.title.text}, shapes=list(frames[at].layout.shapes))
    _controls(fig, times, at)
    _style(fig, times[-1])
    return fig


def means_bar(df, col="Avg JCT (s)"):
    """D15: one series, policy colours, value labels, no legend, one axis."""
    fig = go.Figure(go.Bar(x=df["Policy"], y=df[col], text=[fmt(v) for v in df[col]], textposition="outside",
                           marker={"color": [POLICIES[p].color for p in df.attrs["ids"]]},
                           textfont={"color": COLORS["text_primary"]}, hoverinfo="x+y"))
    fig.update_layout(showlegend=False, paper_bgcolor=COLORS["bg_card"], plot_bgcolor=COLORS["bg_card"],
                      template="none", font={"color": COLORS["text_primary"], "size": MIN_FONT, "family": FONT}, margin={"l": 16, "r": 16, "t": 32, "b": 16},
                      yaxis={"title": col, "gridcolor": COLORS["border"]}, bargap=0.5)
    return fig
