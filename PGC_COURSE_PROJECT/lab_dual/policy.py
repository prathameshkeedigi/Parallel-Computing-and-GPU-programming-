"""Scheduling decisions for the real 2-GPU scheduler.
fifo / sjf / backfill: simulator/REQUIREMENTS.md R3, R9-R11.  pbf (ours): REQUIREMENTS_POLICY.md R19-R21.
qssf (R23): pbf order, no backfill.  befifo (R24): Kueue-style BestEffortFIFO, arrival order, every job that fits starts.
queue: dicts {id, arrival, ngpu, est} in arrival order (for pbf, est = predicted runtime);
free: free GPU ids; running: (expected_end, ngpu); info: optional dict, gets {"shadow": {head_id: time}}."""

ORDER = {"sjf": lambda j: (j["est"], j["arrival"]),
         "pbf": lambda j: (j["ngpu"] * j["est"], j["arrival"]),          # R19: predicted GPU time
         "qssf": lambda j: (j["ngpu"] * j["est"], j["arrival"])}         # R23: same order as pbf


def decide(queue, free, running, now, policy, startup=0.0, info=None):
    q = sorted(queue, key=ORDER[policy]) if policy in ORDER else list(queue)   # stable sort keeps arrival order
    free, out = sorted(free), []
    if policy == "befifo":                               # R24: scan in arrival order, start every job that fits now
        for j in q:
            if j["ngpu"] <= len(free):
                out.append((j, free[:j["ngpu"]])); free = free[j["ngpu"]:]
        return out
    while q and q[0]["ngpu"] <= len(free):              # R9/R10/R19: start head while it fits (gang: all at once)
        j = q.pop(0); out.append((j, free[:j["ngpu"]])); free = free[j["ngpu"]:]
    if policy in ("backfill", "pbf") and q:              # R11 / R20: EASY backfill
        head, avail, shadow = q[0], len(free), float("inf")
        for end, n in sorted(list(running) + [(now + startup + j["est"], len(g)) for j, g in out]):
            avail += n
            if avail >= head["ngpu"]:
                shadow = end; break
        if info is not None:
            info["shadow"] = {head["id"]: shadow}         # R21
        for j in q[1:]:
            if j["ngpu"] <= len(free) and now + startup + j["est"] <= shadow:
                out.append((j, free[:j["ngpu"]])); free = free[j["ngpu"]:]
    return out
