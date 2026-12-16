"""A1, A3, A7-A9, D15, D16, W2.4: Plotly figure settings."""
import plotly.graph_objects as go
from core import figures as G, frames as F, sim_runner as S
from design.tokens import MOTION


def rec(pol="pbf"):
    return F.records_from_result(S.run_example(pol), S.example_jobs(), gpus_per_server=4)


def test_A1_A3_animation_has_frames_play_slider_and_three_panels():
    fig = G.animation(rec(), "pbf", True, n_gpus=4)
    assert len(fig.frames) == len(F.event_times(rec()))
    assert [type(t).__name__ for t in fig.data] == ["Table", "Table", "Bar"]          # queue, GPUs, Gantt
    assert fig.layout.sliders and len(fig.layout.sliders[0].steps) == len(fig.frames)
    assert [b.label for b in fig.layout.updatemenus[0].buttons] == ["Play", "Pause"]


def test_A7_step_index_opens_that_frame_without_play():
    fig = G.animation(rec(), "pbf", True, n_gpus=4, at=3)
    assert fig.layout.sliders[0].active == 3
    assert fig.data[2].x == fig.frames[3].data[2].x


def test_A7_D16_no_loop_and_motion_from_tokens():
    play = G.animation(rec(), "pbf", True, n_gpus=4).layout.updatemenus[0].buttons[0].args[1]
    assert play["frame"]["duration"] == MOTION["frame_ms"]
    assert play["transition"] == {"duration": MOTION["transition_ms"], "easing": MOTION["easing"]}
    assert MOTION["transition_ms"] <= 300 and "loop" not in str(play)


def test_A8_bars_are_tweenable():
    """Machine part only: horizontal go.Bar with base, fixed bar count per frame, so Plotly tweens.
    The >= 24 fps check is done by hand in the browser (Q9)."""
    fig = G.animation(rec(), "pbf", True, n_gpus=4)
    n = len(fig.data[2].x)
    assert fig.data[2].orientation == "h" and fig.data[2].base is not None
    assert all(len(fr.data[2].x) == n for fr in fig.frames)


def test_A9_large_runs_get_a_static_gantt():
    big = [dict(r, id=f"{r['id']}{k}") for k in range(13) for r in rec()]               # 65 jobs
    fig = G.animation(big, "pbf", True, n_gpus=4)
    assert not fig.frames and not fig.layout.sliders and isinstance(fig.data[0], go.Bar)


def test_D15_one_y_axis_and_no_legend_for_one_series():
    fig = G.animation(rec(), "pbf", True, n_gpus=4)
    assert not fig.layout.showlegend
    assert all(getattr(fig.layout, a).overlaying is None for a in ("yaxis", "yaxis2") if getattr(fig.layout, a, None))


def test_W2_4_compare_is_one_figure_with_two_gantt_rows_on_one_slider():
    a, b = rec("fifo"), rec("pbf")
    fig = G.compare([(a, "fifo"), (b, "pbf")], True, n_gpus=4)
    assert [type(t).__name__ for t in fig.data] == ["Bar", "Bar"] and len(fig.layout.sliders) == 1
    assert len(fig.frames) == len(F.event_times(a, b))


def test_W4_3_replay_up_to_three_runs_on_one_clock():
    from core import loaders
    runs = [(F.records_from_sched(loaders.sched("fair", p, 1)), p) for p in ("befifo", "qssf", "pbf")]
    fig = G.compare(runs, True, n_gpus=2)
    assert len(fig.data) == 3 and len(fig.frames) == len(F.event_times(*[r for r, _ in runs]))


def test_D1_figures_ignore_the_global_plotly_template():
    """Importing streamlit sets plotly.io.templates.default = "streamlit"; figures must not depend on it (v2)."""
    import plotly.io as pio
    from core import tables
    from design.tokens import FONT
    recs = rec("fifo")
    build = lambda: (G.animation(recs, "fifo", True, 4).to_json(), G.means_bar(tables.fair_means()).to_json())
    old = pio.templates.default
    try:
        pio.templates.default = "plotly"
        a = build()
        pio.templates.default = "ggplot2"
        b = build()
    finally:
        pio.templates.default = old
    assert a == b
    assert G.means_bar(tables.fair_means()).layout.font.family == FONT
