"""Initialize database and test accounts using .env."""

from dotenv import load_dotenv
from src.utils.config import ROOT
from app.db import initialize

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    initialize()
    print("Database initialized")
