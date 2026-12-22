"""Send aggregate daily report using configured bridge; schedule externally at Riga time."""

from dotenv import load_dotenv
from src.utils.config import ROOT
from app.db import connect
from app.agents import send_daily

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    with connect() as db:
        print(send_daily(db))
