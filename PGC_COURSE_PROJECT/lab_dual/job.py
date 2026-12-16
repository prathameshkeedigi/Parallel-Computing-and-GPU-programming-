"""One synthetic training job on the GPU. Prints one JSON line with its timings.
Usage: python job.py --model cnn --batch 64 --iters 300 [--gpus 2]   (add --dry to test without torch)
--gpus 2: one job on both visible GPUs (torch.nn.DataParallel splits each batch). GPUs are chosen by the
scheduler through CUDA_VISIBLE_DEVICES, so inside the job they are always cuda:0 (and cuda:1)."""
import argparse, json, os, time

p = argparse.ArgumentParser()
p.add_argument("--model", default="cnn", choices=["mlp", "cnn", "lstm", "transformer"])
p.add_argument("--batch", type=int, default=64)
p.add_argument("--iters", type=int, default=300)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--job", default="j0")
p.add_argument("--gpus", type=int, default=1, choices=[1, 2])
p.add_argument("--dry", action="store_true", help="no GPU: sleep 10 ms per iteration (logic test only)")
a = p.parse_args()
t_start = time.time()
rec = {"job": a.job, "model": a.model, "batch": a.batch, "iters": a.iters, "gpus": a.gpus}

if a.dry:
    time.sleep(a.iters * 0.01 / a.gpus)
    rec.update(ms_per_iter=10.0, peak_mem_mb=0.0, device="dry")
else:
    import torch, torch.nn as nn
    dev = "cuda"
    if torch.cuda.device_count() < a.gpus:
        raise SystemExit(f"need {a.gpus} visible GPUs, found {torch.cuda.device_count()}")
    B = a.batch
    if a.model == "mlp":
        net = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 10))
        x = torch.randn(B, 1024, device=dev)
    elif a.model == "cnn":
        net = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
                            nn.MaxPool2d(2), nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))
        x = torch.randn(B, 3, 64, 64, device=dev)
    elif a.model == "lstm":
        class L(nn.Module):
            def __init__(s):
                super().__init__(); s.r = nn.LSTM(256, 512, 2, batch_first=True); s.f = nn.Linear(512, 10)
            def forward(s, x):
                return s.f(s.r(x)[0][:, -1])
        net = L(); x = torch.randn(B, 64, 256, device=dev)
    else:
        class T(nn.Module):
            def __init__(s):
                super().__init__()
                s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True), 4)
                s.f = nn.Linear(256, 10)
            def forward(s, x):
                return s.f(s.e(x).mean(1))
        net = T(); x = torch.randn(B, 128, 256, device=dev)
    net = net.to(dev)
    y = torch.randint(0, 10, (B,), device=dev)
    lossf = nn.CrossEntropyLoss()
    mode = os.environ.get("PGC_DP", "dataparallel") if a.gpus > 1 else "single"
    rec["dp_mode"] = mode
    if mode == "manual":
        # fallback if DataParallel fails: one replica per GPU, half batch each, gradients averaged by hand
        import copy
        nets = [net, copy.deepcopy(net).to("cuda:1")]
        h = B // 2
        xs, ys = [x[:h], x[h:].to("cuda:1")], [y[:h], y[h:].to("cuda:1")]
        opts = [torch.optim.SGD(n.parameters(), lr=0.01) for n in nets]

        def step():
            for n, o, xi, yi in zip(nets, opts, xs, ys):
                o.zero_grad(set_to_none=True)
                lossf(n(xi), yi).backward()
            for p0, p1 in zip(nets[0].parameters(), nets[1].parameters()):
                g = (p0.grad + p1.grad.to("cuda:0")) / 2
                p0.grad.copy_(g); p1.grad.copy_(g.to("cuda:1"))
            for o in opts:
                o.step()
    else:
        if mode == "dataparallel":
            net = nn.DataParallel(net, device_ids=list(range(a.gpus)))
        opt = torch.optim.SGD(net.parameters(), lr=0.01)

        def step():
            opt.zero_grad(set_to_none=True)
            lossf(net(x), y).backward()
            opt.step()

    for _ in range(a.warmup):
        step()
    for i in range(a.gpus):
        torch.cuda.synchronize(i)
    for i in range(a.gpus):
        torch.cuda.reset_peak_memory_stats(i)
    t0 = time.perf_counter()
    for _ in range(a.iters):
        step()
    for i in range(a.gpus):
        torch.cuda.synchronize(i)
    ms = (time.perf_counter() - t0) * 1000 / a.iters
    rec.update(ms_per_iter=round(ms, 3), peak_mem_mb=round(sum(torch.cuda.max_memory_allocated(i) for i in range(a.gpus)) / 2**20, 1),
               device=" + ".join(torch.cuda.get_device_name(i) for i in range(a.gpus)))

rec.update(t_start=round(t_start, 3), t_end=round(time.time(), 3))
rec["wall_s"] = round(rec["t_end"] - rec["t_start"], 3)
print(json.dumps(rec), flush=True)
