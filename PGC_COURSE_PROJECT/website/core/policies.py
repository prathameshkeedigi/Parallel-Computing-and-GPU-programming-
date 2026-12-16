"""Policy registry: simulator name -> display name, rule (README section 4), colour, runtime info, queue key."""
from dataclasses import dataclass
from design.tokens import POLICY_COLORS


@dataclass(frozen=True)
class Policy:
    name: str
    rule: str
    runtime_info: str      # "none" or "predicted" (default mode; "true" only via the upper-bound switch)
    queue_key: str         # display order of the waiting queue (DESIGN_WEB 7): arrival | pred | gputime
    color: str


def _p(pid, name, rule, info, key):
    return pid, Policy(name, rule, info, key, POLICY_COLORS[pid])


POLICIES = dict([
    _p("fifo", "FIFO", "Arrival order. A blocked first job blocks everyone behind it.", "none", "arrival"),
    _p("sjf", "SJF", "Shortest (predicted) runtime first.", "predicted", "pred"),
    _p("backfill", "EASY backfill", "Arrival order. The blocked first job gets a reservation; later jobs may "
       "jump ahead only if they are predicted to end before it.", "predicted", "arrival"),
    _p("qssf", "QSSF", "Smallest predicted GPU-time (GPUs × predicted runtime) first, without backfill.",
       "predicted", "gputime"),
    _p("pbf", "PBF (ours)", "Smallest predicted GPU-time first, then backfill on the predictions.",
       "predicted", "gputime"),
    _p("befifo", "Kueue-style BestEffortFIFO", "Arrival order. If the first job does not fit, every later job "
       "that fits starts. No runtime, no reservation.", "none", "arrival"),
    _p("qssf_be", "qssf_be", "Predicted GPU-time order plus BestEffort fill.", "predicted", "gputime"),
])
