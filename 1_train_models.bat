@echo off
REM Preprocesses data\EcoDyePredict_synthetic_dataset.csv and trains models for all dyes
cd /d %~dp0
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)
python src\train_all_dyes.py
pause
