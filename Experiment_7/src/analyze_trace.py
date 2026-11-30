
"""
Experiment 7: Analyze PyTorch GPU profiler traces.

Reports kernel activity, memory copies, overlap, and idle gaps.
"""

import collections
import json
import sys

GAP_US = 50

COMPUTE_HINTS = (
    "gemm", "sgemm", "cutlass", "cublas",
    "conv", "wmma", "matmul"
)


def merge_intervals(intervals):
    intervals = sorted(intervals)
    merged = []

    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return merged


def interval_total(intervals):
    return sum(end - start for start, end in intervals)


def calculate_overlap(a, b):
    i = 0
    j = 0
    total = 0

    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])

        if end > start:
            total += end - start

        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1

    return total


def classify_kernel(name):
    lower_name = name.lower()

    if any(hint in lower_name for hint in COMPUTE_HINTS):
        return "compute-bound"

    return "memory-bound"


def analyze_trace(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    events = data.get("traceEvents", [])

    kernels = []
    copies = []

    kernel_names = collections.defaultdict(lambda: [0, 0.0])
    copy_names = collections.defaultdict(lambda: [0, 0.0])

    for event in events:
        if event.get("ph") != "X":
            continue

        category = event.get("cat", "")
        start = event.get("ts", 0)
        duration = event.get("dur", 0)
        end = start + duration
        name = event.get("name", "Unknown")

        if category == "kernel":
            kernels.append([start, end])
            kernel_names[name[:60]][0] += 1
            kernel_names[name[:60]][1] += duration

        elif category in ("gpu_memcpy", "gpu_memset"):
            copies.append([start, end])
            copy_names[name[:60]][0] += 1
            copy_names[name[:60]][1] += duration

    if not kernels:
        print(f"\n{path}: No GPU kernels found in this trace.")
        print("Check that CUDA profiling completed successfully.")
        return None

    kernels = merge_intervals(kernels)
    copies = merge_intervals(copies)

    start_time = min(
        kernels[0][0],
        copies[0][0] if copies else kernels[0][0]
    )

    end_time = max(
        kernels[-1][1],
        copies[-1][1] if copies else kernels[-1][1]
    )

    span = end_time - start_time
    busy = interval_total(kernels)
    copy_busy = interval_total(copies)
    overlap = calculate_overlap(kernels, copies)

    gaps = [
        kernels[i + 1][0] - kernels[i][1]
        for i in range(len(kernels) - 1)
        if kernels[i + 1][0] > kernels[i][1]
    ]

    large_gaps = [gap for gap in gaps if gap > GAP_US]

    print("\n" + "=" * 75)
    print(path)
    print("=" * 75)

    print(f"Profiled window             : {span / 1000:9.2f} ms")
    print(f"Kernel busy time            : {busy / 1000:9.2f} ms")
    print(f"GPU utilization (busy/span) : {100 * busy / span:9.1f} %")
    print(f"Copy busy time              : {copy_busy / 1000:9.2f} ms")
    print(f"Copy/kernel overlap         : {overlap / 1000:9.2f} ms")
    print(
        f"Idle gaps > {GAP_US} us          : {len(large_gaps):9d} "
        f"(total {sum(large_gaps) / 1000:.2f} ms)"
    )

    print("\nKERNELS")
    print(f"{'Calls':>7} {'Total ms':>12} {'Classification':<16} Name")

    for name, (count, duration) in sorted(
        kernel_names.items(),
        key=lambda item: -item[1][1]
    ):
        print(
            f"{count:7d} {duration / 1000:12.2f} "
            f"{classify_kernel(name):<16} {name}"
        )

    print("\nMEMORY COPIES")
    print(f"{'Calls':>7} {'Total ms':>12} Name")

    for name, (count, duration) in sorted(
        copy_names.items(),
        key=lambda item: -item[1][1]
    ):
        print(f"{count:7d} {duration / 1000:12.2f} {name}")

    return span, busy, copy_busy, overlap, len(large_gaps)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: python analyze_trace.py trace_baseline.json "
            "[trace_optimized.json]"
        )

    results = []

    for path in sys.argv[1:]:
        result = analyze_trace(path)

        if result is not None:
            results.append((path, result))

    if len(results) > 1:
        print("\n" + "=" * 75)
        print("COMPARISON SUMMARY")
        print("=" * 75)

        print(
            f"{'File':<25} {'Window ms':>11} "
            f"{'Util %':>9} {'Overlap ms':>12} {'Gaps':>7}"
        )

        for path, (span, busy, copy_busy, overlap, gap_count) in results:
            utilization = 100 * busy / span if span else 0

            print(
                f"{path:<25} {span / 1000:11.2f} "
                f"{utilization:9.1f} {overlap / 1000:12.2f} "
                f"{gap_count:7d}"
            )


if __name__ == "__main__":
    main()
