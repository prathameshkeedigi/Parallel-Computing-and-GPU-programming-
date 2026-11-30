
"""
Experiment 7: Profiling and GPU Utilization

Baseline:
  Pageable host memory, blocking copies, default stream.

Optimized:
  Pinned host memory, separate copy and compute streams,
  double buffering, and CUDA events.
"""

import argparse
import math
import time

import torch


def make_weights(n):
    generator = torch.Generator().manual_seed(1)
    weights = torch.randn(n, n, generator=generator)
    return (weights / math.sqrt(n)).cuda()


def make_host_batches(rows, cols, pinned, unique=4):
    """Create a small reusable collection of host batches."""
    generator = torch.Generator().manual_seed(0)
    batches = []

    for _ in range(unique):
        batch = torch.randn(rows, cols, generator=generator)
        if pinned:
            batch = batch.pin_memory()
        batches.append(batch)

    return batches


def compute(x, weights, reps):
    """GEMM, element-wise operations, and reduction."""
    y = x

    for _ in range(reps):
        y = y @ weights
        y = torch.relu(y)
        y = y.mul_(0.5).add_(1.0)

    return y.sum(dim=1)


def run_baseline(host, weights, reps, nbatches):
    """Baseline: pageable memory and blocking transfers."""
    results = []

    for i in range(nbatches):
        x = host[i % len(host)].cuda()
        result = compute(x, weights, reps)
        results.append(result.cpu())

    torch.cuda.synchronize()
    return torch.stack(results)


def run_optimized(host, weights, reps, nbatches):
    """Optimized: pinned memory, two streams, and double buffering."""
    rows, cols = host[0].shape

    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()

    buffers = [
        torch.empty(rows, cols, device="cuda"),
        torch.empty(rows, cols, device="cuda")
    ]

    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]

    output_host = torch.empty(
        nbatches, rows, pin_memory=True
    )

    torch.cuda.synchronize()

    # Initially, both buffers are available.
    for event in freed:
        event.record(compute_stream)

    def issue_copy(batch_index):
        buffer_index = batch_index % 2

        # Do not overwrite a buffer until its previous computation is done.
        copy_stream.wait_event(freed[buffer_index])

        with torch.cuda.stream(copy_stream):
            buffers[buffer_index].copy_(
                host[batch_index % len(host)],
                non_blocking=True
            )
            copied[buffer_index].record(copy_stream)

    # Start the first transfer.
    issue_copy(0)

    for i in range(nbatches):
        buffer_index = i % 2

        # Prefetch the next batch while the current batch is being processed.
        if i + 1 < nbatches:
            issue_copy(i + 1)

        # Computation waits only for its own input transfer.
        compute_stream.wait_event(copied[buffer_index])

        with torch.cuda.stream(compute_stream):
            result = compute(
                buffers[buffer_index],
                weights,
                reps
            )

            # Mark this buffer reusable after its computation.
            freed[buffer_index].record(compute_stream)

            # Copy the result to pinned host memory asynchronously.
            output_host[i].copy_(result, non_blocking=True)

    torch.cuda.synchronize()
    return output_host


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 7 GPU profiling workload"
    )

    parser.add_argument(
        "--mode",
        choices=["baseline", "optimized"],
        required=True
    )
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-batches", type=int, default=10)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not available. Check the driver and PyTorch installation."
        )

    pinned = args.mode == "optimized"

    workload = run_optimized if pinned else run_baseline

    host = make_host_batches(
        args.rows,
        args.cols,
        pinned
    )

    weights = make_weights(args.cols)

    print("GPU             :", torch.cuda.get_device_name(0))
    print("Mode            :", args.mode)
    print(
        "Batch size      :",
        f"{args.rows * args.cols * 4 / 1e6:.0f} MB"
    )

    # Warm-up: initialize CUDA, cuBLAS, and memory allocation.
    workload(host, weights, args.reps, 3)
    torch.cuda.synchronize()

    # Timed execution.
    start = time.perf_counter()

    results = workload(
        host,
        weights,
        args.reps,
        args.batches
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    checksum = results.double().sum().item()

    print("Batches         :", args.batches)
    print(f"Total time      : {elapsed:.3f} s")
    print(f"Per batch       : {elapsed / args.batches * 1000:.2f} ms")
    print(f"Throughput      : {args.batches / elapsed:.1f} batches/s")
    print(f"Checksum        : {checksum:.6e}")

    if args.profile:
        from torch.profiler import profile, ProfilerActivity

        print("\nCollecting CUDA profiler trace...")

        with profile(
            activities=[
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA
            ]
        ) as profiler:
            workload(
                host,
                weights,
                args.reps,
                args.profile_batches
            )
            torch.cuda.synchronize()

        trace_name = f"trace_{args.mode}.json"
        profiler.export_chrome_trace(trace_name)

        print("Trace saved     :", trace_name)

        try:
            print(
                profiler.key_averages().table(
                    sort_by="cuda_time_total",
                    row_limit=10
                )
            )
        except Exception as error:
            print("Profiler summary unavailable:", error)


if __name__ == "__main__":
    main()
