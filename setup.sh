#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
if [ ! -f .env ]; then cp ../08_Credentials/.env .env; fi
python -m scripts.download_data
python -m scripts.setup_db
python -m scripts.load_data
