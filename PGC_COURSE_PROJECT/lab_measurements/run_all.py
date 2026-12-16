"""E4: 40-job random traces, 3 seeds x (FIFO, SJF) x (1, 2 slots) = 12 runs (~33 min on the lab GPU).
Each run saves its own CSV at once, so stopping early keeps the finished runs."""
import subprocess, sys, time
extra = sys.argv[1:]  # e.g. --njobs 6 --dry for a quick test
t0, n, done = time.time(), 0, 0
runs = [(s, p, k) for s in (1, 2, 3) for k in (1, 2) for p in ("fifo", "sjf")]
for seed, pol, slots in runs:
    t = time.time()
    subprocess.run([sys.executable, "mini_scheduler.py", "--policy", pol, "--slots", str(slots), "--seed", str(seed)] + extra, check=True)
    done += 1
    el = time.time() - t0
    print(f"=== run {done}/12 seed={seed} {pol} s{slots} took {time.time()-t:.0f}s | elapsed {el/60:.1f} min | est. left {el/done*(12-done)/60:.1f} min ===", flush=True)
