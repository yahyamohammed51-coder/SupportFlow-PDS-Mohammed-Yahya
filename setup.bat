@echo off
cd /d "%~dp0"
python -m venv .venv || exit /b 1
call .venv\Scripts\activate.bat || exit /b 1
python -m pip install -r requirements.txt || exit /b 1
if not exist .env copy "..\08_Credentials\.env" .env
python -m scripts.download_data || exit /b 1
python -m scripts.setup_db || exit /b 1
python -m scripts.load_data || exit /b 1
