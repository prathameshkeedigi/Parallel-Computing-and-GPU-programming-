# Fair lab rerun (Option A): step by step (PowerShell)

Plan: 3 policies (BestEffortFIFO, QSSF, PBF) x 10 seeds = 30 runs. QSSF and PBF use the same R18 predictor;
BestEffortFIFO uses no runtime. Rules: `REQUIREMENTS_POLICY.md` R23-R27.
Total time: about 90 min (setup 5 min, check 1 min, runs about 85 min; 2.8 min per run measured in the first lab run).

**Use the same PC as the first lab run (2 x NVIDIA RTX 4500 Ada).** The program stops by itself on other GPUs.

## 1. Copy and extract
1. Copy `lab_fair.zip` to the lab PC.
2. Right-click -> Extract All -> Desktop. You get `Desktop\lab_fair\` with `run_dual.py` inside.
   Keep it separate from the old `Desktop\lab_dual\` folder (do not mix the two).

## 2. Open PowerShell in the folder
```
cd $HOME\Desktop\lab_fair\lab_fair
dir run_dual.py
```
`dir` must list `run_dual.py` (if not, `cd` one folder up or down until it does).

## 3. Check GPUs and PyTorch (1 min)
```
nvidia-smi
python run_dual.py --fair --check
```
- `nvidia-smi` must show 2 GPUs, both `RTX 4500 Ada`.
- Wait for `CHECK PASSED`. If you see `STOP: ...`, take a photo of the screen and do not continue.
- If `python` is not found, use `py` instead of `python` in every command.

## 4. Run (about 85 min)
```
python run_dual.py --fair
```
- Do not close PowerShell, do not run other GPU programs, keep the PC plugged in and awake.
- The screen shows `fair run 1/30`, `2/30`, ... Each seed runs its 3 policies one after another.
- At the end: `ALL DONE` and `zipped -> ...results_fair_seeds1-10.zip`.

## 5. If time runs out or it stops
- Best: wait until a seed is finished (the run number is 3, 6, 9, ... 30), then press `Ctrl+C`.
  Unfinished seeds are left out of the analysis, finished seeds still count.
- To continue later on the same PC: run `python run_dual.py --fair` again; finished runs are skipped.
- If you stop early, no zip is made: right-click the folder `results_fair` -> Send to -> Compressed (zipped) folder.
- If you see `STOP: the generated trace differs ...`: do not continue; send a photo of the screen.

## 6. Bring back
- `results_fair_seeds1-10.zip` (or your zipped `results_fair` folder). It holds every `sched_*.csv`, the traces,
  `run_log.txt` and `env_nvidia_smi.txt`. Put it in `PGC_COURSE_PROJECT\` on the laptop and tell Claude.
