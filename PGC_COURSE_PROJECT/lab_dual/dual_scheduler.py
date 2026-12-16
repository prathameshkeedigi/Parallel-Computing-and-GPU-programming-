"""E8: a real scheduler on 2 GPUs. Mixed trace of 1-GPU and 2-GPU jobs.
Policies: fifo | befifo (Kueue-style, R24) | sjf | backfill | qssf (R23) | pbf (ours; REQUIREMENTS_POLICY.md).
Usage: python dual_scheduler.py --policy pbf --seed 1 [--pred r18|q75|exact] [--out DIR] [--njobs 30] [--dry]
--pred (R22, fair comparison): which runtime estimate the policy sees. Default: exact for sjf/backfill (first lab
run), r18 for pbf and qssf; fifo and befifo use no runtime.
Inputs: results_dual/profile_gpu.csv (E6), scaling.csv (E7) for job speeds (fallback 10 ms/iter if missing).
Outputs (in --out): trace_seed<N>.csv + history_seed<N>.csv (same for every policy; checked against existing copies,
R25.3) and sched_<policy>[_<pred>]_seed<N>.csv (R25.4)."""
import argparse, os, time
from common import job_cmd, start, finish, write_csv, RES
from trace_gen import load_speed, make_trace, check_then_write, out_name
from policy import decide
from predictor import predict

ap = argparse.ArgumentParser()
ap.add_argument("--policy", choices=["fifo", "befifo", "sjf", "backfill", "qssf", "pbf"], default="fifo")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--njobs", type=int, default=30)
ap.add_argument("--p2", type=float, default=0.3, help="share of 2-GPU jobs")
ap.add_argument("--users", type=int, default=6)
ap.add_argument("--dry", action="store_true")
ap.add_argument("--pred", choices=["exact", "r18", "q75"], default=None)
ap.add_argument("--out", default=RES, help="output folder (R25.2); default results_dual")
a = ap.parse_args()
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
PRED = a.pred or ("r18" if a.policy in ("pbf", "qssf") else "exact")
Q = 0.75 if PRED == "q75" else 0.5

# job speeds and start-up estimate from the first-run files (E6, E7); trace identical for every policy of a seed (R25)
speed, STARTUP = load_speed(RES)
trace, history = make_trace(a.seed, a.njobs, a.p2, a.users, speed, STARTUP)
# dry (logic-test) runs get their own files and are never compared with real traces
sfx = "_dry" if a.dry else ""
for name, rows in ((f"trace_seed{a.seed}", trace),
                   (f"history_seed{a.seed}", [{"user": u, "ngpu": n, "runtime_s": r} for u, n, r in history])):
    own = os.path.join(OUT, name + sfx + ".csv")
    check_then_write(own, rows, [own] + ([] if a.dry else [os.path.join(RES, name + ".csv")]))
print(f"policy={a.policy} pred={PRED} seed={a.seed} startup_est={STARTUP:.2f}s jobs={len(trace)}", flush=True)

# ---- live scheduling loop ----
t0 = time.time()
pending, queue, running, free, rows, reserved = list(trace), [], {}, [0, 1], [], {}
while pending or queue or running:
    now = time.time() - t0
    for jid, (p, j, ts, gp) in list(running.items()):
        if p.poll() is not None:
            r = finish(p); te = time.time() - t0
            history.append((j["user"], j["ngpu"], round(te - ts, 3)))        # R18: learn from finished jobs only
            res = reserved.get(jid, "")
            rows.append({"job": jid, "user": j["user"], "model": j["model"], "batch": j["batch"], "ngpu": j["ngpu"],
                         "iters": j["iters"], "submit_s": j["arrival"], "start_s": round(ts, 3), "end_s": round(te, 3),
                         "wait_s": round(ts - j["arrival"], 3), "jct_s": round(te - j["arrival"], 3),
                         "gpus": "+".join(map(str, gp)), "ms_per_iter": r["ms_per_iter"], "est_s": j["est"],
                         "pred_s": j.get("pred", ""), "reserved_s": res if res == "" else round(res, 3),
                         "head_delay_s": "" if res == "" else round(max(0.0, ts - res), 3),
                         "overtook": j["overtook"]})
            print(rows[-1], flush=True)
            free = sorted(free + gp); del running[jid]
    while pending and pending[0]["arrival"] <= now:
        j = pending.pop(0)
        j["pred"] = round(predict(j["user"], j["ngpu"], history, STARTUP + 2.0, Q), 3)   # prediction at arrival
        queue.append(j)
    if PRED != "exact":            # the policy sees predictions only (pbf always; baselines when --pred is given)
        view = [dict(j, est=j["pred"]) for j in queue]
        run_info = [(ts + j["pred"], len(gp)) for (_, j, ts, gp) in running.values()]
    else:                          # baselines: exact estimate (upper bound, as in P12)
        view = list(queue)
        run_info = [(ts + j["est"], len(gp)) for (_, j, ts, gp) in running.values()]
    info = {}
    for jv, gp in decide(view, free, run_info, now, a.policy, 0.0, info):  # est already includes start-up
        j = next(x for x in queue if x["id"] == jv["id"])
        j["overtook"] = sum(1 for x in queue if x["arrival"] < j["arrival"])
        queue.remove(j); free = [x for x in free if x not in gp]
        cmd = job_cmd(j["model"], j["batch"], j["iters"], j["id"], j["ngpu"], a.dry)
        running[j["id"]] = (start(cmd, gp), j, time.time() - t0, gp)
    for hid, sh in info.get("shadow", {}).items():                          # R21: first reservation per job
        if hid not in running and sh != float("inf"):
            reserved.setdefault(hid, sh)
    time.sleep(0.05)

rows.sort(key=lambda r: r["job"])
jct = [r["jct_s"] for r in rows]
delayed = [r for r in rows if r["head_delay_s"] not in ("", 0.0)]
print(f"policy={a.policy} pred={PRED} seed={a.seed} avg JCT={sum(jct)/len(jct):.2f}s makespan={max(r['end_s'] for r in rows):.2f}s "
      f"reserved jobs={sum(1 for r in rows if r['reserved_s'] != '')} delayed past reservation={len(delayed)}")
write_csv(os.path.join(OUT, out_name(a.policy, a.pred, a.seed, a.dry)), rows)
