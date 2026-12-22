# SupportFlow AI | Customer Support and Predictive Analytics
AI-assisted development version for Mohammed Yahya (Group 4760). Review and adapt before any submission. Dataset used for this build: BANKING77, an openly licensed annotated banking-support intent benchmark. Approval proof for this specific dataset is outstanding.

The previous V5 project is preserved in legacy/ (do not deploy that archive here). A separate Python web app adds ML classification, real evaluation, SQLite, role-based access, and auditable eight-role workflow. Seven non-ML agent artifacts are deterministic, human-reviewed workflow outputs; they do not claim autonomous LLM inference. EMP-03 executes the trained classifier. V5 remains available independently for Ollama-based execution. Optional Google Sheet/email aggregate bridge requires your account setup.

## Quick start
Read INSTALL.md. Copy ../08_Credentials/.env privately. Windows setup.bat then run.bat; Linux/macOS bash setup.sh then bash run.sh. Open http://127.0.0.1:8501. See pinned requirements.txt (Python 3.12).
Run python -m src.pipeline, pytest -v --cov=src --cov=app, ruff check . and six notebooks. Run Docker via docker compose up --build after configuring .env. Public URL/GitHub/video: pending owner setup. No invented hosting evidence.
Dataset attribution: Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders, https://arxiv.org/abs/2003.04807; https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data; CC BY 4.0. No deployment credentials included in repository.
