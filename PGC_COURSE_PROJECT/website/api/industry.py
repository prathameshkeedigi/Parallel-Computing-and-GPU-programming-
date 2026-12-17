"""P4 (REQUIREMENTS.md D2): industry tools. Every sentence quotes or restates an official documentation page,
fetched on 2026-12-17. Nothing here comes from memory; "Not found in the docs we read" where a page is silent."""

CHECKED = "Checked against the official documentation on 2026-12-17."
KUEUE = "https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/"
TOOLS = [
    {"key": "kueue", "name": "Kueue (Kubernetes)",
     "what": ("Kueue is a kubernetes-native system that manages quotas and how jobs consume them.",
              "https://kueue.sigs.k8s.io/docs/overview/"),
     "rows": [
         ("Queue order", "StrictFIFO: older workloads that cannot be admitted block newer ones. BestEffortFIFO: they "
          "\"will not block newer Workloads that fit in the available quota.\" The default is BestEffortFIFO.", KUEUE),
         ("Priority", "\"Workloads are ordered first by priority and then by .metadata.creationTimestamp.\"", KUEUE),
         ("Quotas and sharing", "Each ClusterQueue has a nominalQuota; ClusterQueues in the same cohort \"can borrow "
          "unused quota from each other.\"", KUEUE),
         ("All GPUs at once", "\"All-or-nothing with ready Pods: A timeout-based implementation of All-or-nothing "
          "scheduling.\"", "https://kueue.sigs.k8s.io/docs/overview/"),
         ("Preemption", "\"Preemption is the process of evicting one or more admitted Workloads to accommodate "
          "another Workload.\"", "https://kueue.sigs.k8s.io/docs/concepts/preemption/"),
         ("Uses predicted run times", "Not found in the docs we read.", None),
     ],
     "ours": "Our Kueue-style BestEffortFIFO copies only the BestEffortFIFO queue order. It has no quotas, cohorts "
             "or preemption, so we call it Kueue-style, not Kueue (project README, D10)."},
    {"key": "volcano", "name": "Volcano (Kubernetes)",
     "what": ("\"Volcano is a cloud native system for high-performance workloads.\"", "https://volcano.sh/en/docs/"),
     "rows": [
         ("Queue order", "The priority plugin \"compares the priorities of two jobs or tasks\"; scheduler actions run "
          "in the order they are configured.", "https://volcano.sh/en/docs/plugins/"),
         ("Quotas and sharing", "\"Support resource borrowing, reclaiming and preemption between queues.\" The DRF "
          "plugin gives tasks with fewer resources a higher priority.", "https://volcano.sh/en/docs/"),
         ("All GPUs at once", "Gang scheduling: \"Ensure all tasks of a job start simultaneously, suitable for "
          "distributed training and big data scenarios.\"", "https://volcano.sh/en/docs/"),
         ("Backfill", "The backfill action \"deals with BestEffort Pods (pods that do not specify resource "
          "requests)\". It does not use job run times.", "https://volcano.sh/en/docs/actions/"),
         ("Preemption", "The preempt action handles \"preemptive scheduling of high priority tasks in the same "
          "queue according to priority rules.\"", "https://volcano.sh/en/docs/actions/"),
         ("Uses predicted run times", "Not found in the docs we read.", None),
     ],
     "ours": "Our simulator uses the same gang rule: a job starts only when all its GPUs are free. We do not model "
             "Volcano's queues, DRF or preemption."},
    {"key": "slurm", "name": "Slurm (HPC clusters)",
     "what": ("Slurm schedules jobs and \"supports the ability to define and schedule arbitrary Generic RESources "
              "(GRES)\", such as GPUs.", "https://slurm.schedmd.com/gres.html"),
     "rows": [
         ("Queue order", "The builtin scheduler \"attempts to schedule jobs in a strict priority order within each "
          "partition/queue.\"", "https://slurm.schedmd.com/sched_config.html"),
         ("Backfill", "\"Backfill scheduling will start lower priority jobs if doing so does not delay the expected "
          "start time of any higher priority jobs.\"", "https://slurm.schedmd.com/sched_config.html"),
         ("Quotas and sharing", "Fair-share: \"those jobs charging accounts that are under-serviced are scheduled "
          "first.\"", "https://slurm.schedmd.com/priority_multifactor.html"),
         ("Uses predicted run times", "No. Backfill uses the time limit the user gives: \"reasonably accurate time "
          "limits are important for backfill scheduling to work well.\"", "https://slurm.schedmd.com/sched_config.html"),
     ],
     "ours": "Our EASY backfill follows the same idea as Slurm's backfill. PBF (ours) replaces the user's time "
             "limit with a predicted run time. The Helios clusters ran Slurm (paper P12)."},
]


def industry():
    return {"doc_title": "Industry tools · GPU cluster scheduling simulator", "title": "What industry uses",
            "intro": "Three widely used open-source schedulers, and how each one relates to the policies in our "
                     "simulator.", "checked": CHECKED, "tools": [
                {"key": t["key"], "name": t["name"], "what": {"text": t["what"][0], "url": t["what"][1]},
                 "rows": [{"topic": a, "text": b, "url": c} for a, b, c in t["rows"]], "ours": t["ours"]}
                for t in TOOLS]}
