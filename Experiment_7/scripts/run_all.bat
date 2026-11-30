@echo off
:: Experiment 7 - Profiling and GPU Utilization
:: Run from the Experiment_7 folder in a normal Command Prompt.
:: Before each run, start GPU logging in a SECOND terminal and stop it with Ctrl+C after the run:
::   nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
::   nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv

nvidia-smi
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

:: Step 1: baseline (pageable memory, one stream) -> trace_baseline.json
python src\gpu_workload.py --mode baseline --profile

:: Step 2: analyze the baseline trace
python src\analyze_trace.py trace_baseline.json

:: Step 4: optimized (pinned memory, two streams, double buffering) -> trace_optimized.json
python src\gpu_workload.py --mode optimized --profile

:: Step 5: compare both traces
python src\analyze_trace.py trace_baseline.json trace_optimized.json

:: Open the trace files at https://ui.perfetto.dev to see the timelines.
