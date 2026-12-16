# Dual-GPU lab work: step by step (PowerShell)

Total time: about 60-75 min (setup 5-10 min, check 1 min, experiments 45-60 min).

## 1. Copy the folder
1. Copy `lab_dual.zip` to the lab PC (pen drive / email to yourself / Drive).
2. Right-click it -> Extract All -> extract to the Desktop. You should now have `Desktop\lab_dual\` containing `run_dual.py`.

## 2. Open PowerShell in that folder
1. Press the Windows key, type `powershell`, press Enter.
2. Type (change the path if you extracted somewhere else):
   ```
   cd $HOME\Desktop\lab_dual
   ```
3. Check you are in the right place:
   ```
   dir run_dual.py
   ```
   It must list `run_dual.py`.

## 3. Check the GPUs and PyTorch
```
nvidia-smi
python -c "import torch;print(torch.__version__, torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```
- `nvidia-smi` must show **2 GPUs**.
- The python line must print a version and **2** with two GPU names.
- If it says `No module named torch`, install it (needs internet, ~3 GB):
  ```
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  ```
  then repeat the python line.
- If `python` is not found, try `py` instead of `python` in every command below.
- If it prints `1` or `0` GPUs: stop and send a photo/screenshot of both outputs.

## 4. Quick check (1 minute)
```
python run_dual.py --check
```
- Wait for `CHECK PASSED`.
- It also tests a job on both GPUs. If the normal method fails it switches to a fallback by itself (written in the log).
- If you see `STOP: ...`, send a photo of the screen and do not continue.

## 5. Run all experiments (45-60 min)
```
python run_dual.py
```
- Do not close PowerShell, do not run other GPU programs, keep the PC plugged in and awake.
- Order: E6 (each GPU alone) -> E7 (1 GPU vs 2 GPUs) -> E8 baselines (fifo, sjf, backfill x seeds 1, 2, 3)
  -> E8 our policy PBF (seeds 1, 2, 3) last.
- At the end you see `ALL DONE` and `zipped -> ...results_dual.zip`.

## 6. If something stops halfway
- Just run `python run_dual.py` again: finished parts are skipped automatically.
- Or re-run only one part, e.g.:
  ```
  python run_dual.py --only e8
  ```
  (`e6`, `e7` or `e8`). E8 needs the E6 and E7 files, so run in that order.

## 7. Bring back
- `Desktop\lab_dual\results_dual.zip` (all CSVs + `run_log.txt` + `env_nvidia_smi.txt`).
- Put it in `PGC_COURSE_PROJECT\` on the laptop and tell Claude.

## What each experiment measures
| Part | Output | Question |
|---|---|---|
| E6 | `profile_gpu.csv` | Are GPU 0 and GPU 1 equally fast? |
| E7 | `scaling.csv` | How much faster is a job on 2 GPUs than on 1? |
| E8 | `trace_seed*.csv`, `history_seed*.csv`, `sched_<policy>_seed*.csv` | Real gang scheduling, fragmentation and backfill on 2 GPUs |
| E8-PBF | `sched_pbf_seed*.csv` | Our policy: predicted runtimes, GPU-time priority, backfill; `head_delay_s` shows wrong predictions |
