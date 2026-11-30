@echo off
:: Experiment 6 - Memory Optimization in CUDA
:: Run from the Experiment_6 folder inside a Visual Studio Developer Command Prompt.
:: Change sm_120 to match your GPU (sm_89 = RTX 40-series, sm_86 = RTX 30-series, sm_75 = Tesla T4).

nvidia-smi
nvcc --version

nvcc -O2 -arch=sm_120 src\exp6.cu -o exp6.exe
if errorlevel 1 (
    echo Build failed.
    exit /b 1
)

:: The manual asks for at least three runs; record each one.
for /L %%i in (1,1,3) do (
    echo.
    echo ===== Run %%i =====
    exp6.exe
)

:: Optional smaller sizes: transpose N = 2048, matmul N = 512
:: exp6.exe 2048 512
