"""Fact-only captions (A6): the five templates of DESIGN_WEB 7, filled with record values only."""
from core.frames import event_times, queue_before


def fmt(x):
    return f"{x:.2f}".rstrip("0").rstrip(".")


def captions(recs, policy, online):
    """{event time: [sentences]}; per time: finishes, arrivals, then starts."""
    out = {}
    for t in event_times(recs):
        lines = [f"t = {fmt(t)} s: {r['id']} finishes." for r in recs if r["end"] == t]
        lines += [f"t = {fmt(t)} s: {r['id']} arrives (needs {r['ngpu']} GPU{'s' if r['ngpu'] > 1 else ''})."
                  for r in recs if r["arrival"] == t]
        q = queue_before(recs, t, policy, online)
        for i, r in enumerate(q):
            if r["start"] != t:
                continue
            lines.append(f"t = {fmt(t)} s: {r['id']} starts on GPU {'+'.join(map(str, r['gpus']))}.")
            passed = [o for o in q[:i] if o["start"] > t]          # ahead of it in the queue, still waiting
            if passed:
                lines.append(f"{r['id']} started ahead of {passed[0]['id']}, which was ahead of it in the queue.")
            if r["reserved"] is not None and r["head_delay"] is not None:
                lines.append(f"{r['id']} was reserved for t = {fmt(r['reserved'])} s and started "
                             f"{fmt(r['head_delay'])} s later.")
        out[t] = lines
    return out
