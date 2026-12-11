@echo off
setlocal
set "COMFY=D:\ComfyUI-torch2.9-cu130-cp313-v1.2"
set "REPO=%COMFY%\ComfyUI\custom_nodes\ComfyUI-SpatialDirector"
if not exist "%REPO%\spatial_director\resolved_cinematic_scene.py" set /p "REPO=Path to ComfyUI-SpatialDirector: "
set "PY=%COMFY%\python_embeded\python.exe"
if not exist "%PY%" set /p "PY=Full path to ComfyUI python.exe: "
set "PYTHONIOENCODING=utf-8"
"%PY%" "%~dp0diagnose_rcs.py" "%REPO%"
pause
