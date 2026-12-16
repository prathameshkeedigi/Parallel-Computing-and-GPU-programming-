import csv, sys, statistics as st, os
R = sys.argv[1]
rd = lambda f: list(csv.DictReader(open(os.path.join(R, f), encoding="utf-8")))
f = float
print("== E6 profile: GPU0 vs GPU1 (mean ms/iter over reps) ==")
p = rd("profile_gpu.csv"); d = {}
for r in p: d.setdefault((r["model"], r["batch"], r["gpu"]), []).append(f(r["ms_per_iter"]))
starts = [f(r["wall_s"]) - int(r["iters"])*f(r["ms_per_iter"])/1000 for r in p]
diffs = []
for (m, b, g) in sorted(d):
    if g == "0":
        a, c = st.mean(d[(m,b,"0")]), st.mean(d[(m,b,"1")]); diffs.append((c-a)/a*100)
        print(f"{m:12s} b{b:4s} g0={a:7.3f} g1={c:7.3f} diff={(c-a)/a*100:+5.1f}%  mem={[r['peak_mem_mb'] for r in p if r['model']==m and r['batch']==b][0]}MB")
print(f"mean |g1-g0| = {st.mean(abs(x) for x in diffs):.2f}%  startup mean={st.mean(starts):.3f}s min={min(starts):.3f} max={max(starts):.3f}")
print("== E7 scaling: 1 vs 2 GPUs ==")
s = rd("scaling.csv"); d = {}
for r in s: d.setdefault((r["model"], r["batch"], r["gpus"]), []).append((f(r["ms_per_iter"]), f(r["wall_s"]), r["dp_mode"]))
for (m, b, g) in sorted(d):
    if g == "1":
        a = st.mean(x[0] for x in d[(m,b,"1")]); c = st.mean(x[0] for x in d[(m,b,"2")])
        wa = st.mean(x[1] for x in d[(m,b,"1")]); wc = st.mean(x[1] for x in d[(m,b,"2")])
        print(f"{m:12s} b{b:4s} 1gpu={a:7.3f} 2gpu={c:7.3f} speedup={a/c:5.2f}x  wall {wa:.2f}->{wc:.2f}s  mode={d[(m,b,'2')][0][2]}")
print("== E8 per policy ==")
pol = ["fifo","sjf","backfill","pbf"]; agg = {}
for P in pol:
    for S in (1,2,3):
        rows = rd(f"sched_{P}_seed{S}.csv")
        jct = [f(r["jct_s"]) for r in rows]; w = [f(r["wait_s"]) for r in rows]
        mk = max(f(r["end_s"]) for r in rows) - min(f(r["submit_s"]) for r in rows)
        g2 = [f(r["wait_s"]) for r in rows if r["ngpu"]=="2"]; g1 = [f(r["wait_s"]) for r in rows if r["ngpu"]=="1"]
        busy = sum((f(r["end_s"])-f(r["start_s"]))*int(r["ngpu"]) for r in rows)
        ov = sum(1 for r in rows if r["overtook"] not in ("","0"))
        hd = [f(r["head_delay_s"]) for r in rows if r["head_delay_s"]]
        gang_ok = all((r["gpus"]=="0+1") == (r["ngpu"]=="2") for r in rows)
        agg.setdefault(P, []).append((st.mean(jct), st.mean(w), mk, st.mean(g1), st.mean(g2) if g2 else float('nan'), max(w)))
        print(f"{P:8s} s{S} n={len(rows)} avgJCT={st.mean(jct):6.2f} avgWait={st.mean(w):6.2f} maxWait={max(w):6.2f} makespan={mk:6.2f} wait1g={st.mean(g1):6.2f} wait2g={st.mean(g2) if g2 else float('nan'):6.2f} n2g={len(g2)} util={busy/(2*mk)*100:5.1f}% overtakers={ov} reservations={len(hd)} headDelay>0={sum(1 for h in hd if h>0)} maxHD={max(hd) if hd else 0:.2f} gangOK={gang_ok}")
print("== E8 mean over seeds ==")
for P in pol:
    a = agg[P]; print(f"{P:8s} JCT={st.mean(x[0] for x in a):6.2f} wait={st.mean(x[1] for x in a):6.2f} makespan={st.mean(x[2] for x in a):6.2f} wait1g={st.mean(x[3] for x in a):6.2f} wait2g={st.mean(x[4] for x in a):6.2f} maxwait={st.mean(x[5] for x in a):6.2f}")
print("== est / pred vs actual runtime ==")
for P in ("sjf","pbf"):
    for S in (1,2,3):
        rows = rd(f"sched_{P}_seed{S}.csv")
        act = [f(r["end_s"])-f(r["start_s"]) for r in rows]
        e = [abs(f(r["est_s"])-a)/a*100 for r,a in zip(rows,act)]
        pr = [abs(f(r["pred_s"])-a)/a*100 for r,a in zip(rows,act) if r["pred_s"]]
        w2 = sum(1 for r,a in zip(rows,act) if r["pred_s"] and 0.5 <= f(r["pred_s"])/a <= 2)
        print(f"{P} s{S} est MAPE={st.mean(e):5.1f}%  pred MAPE={st.mean(pr):5.1f}%  pred within2x={w2}/{len(pr)}")
