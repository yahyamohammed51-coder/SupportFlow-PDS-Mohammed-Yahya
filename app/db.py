"""SQLite schema, seeded role accounts, audit and portable database connection."""

import os
import sqlite3
from pathlib import Path
from werkzeug.security import generate_password_hash
from src.utils.config import ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, role TEXT CHECK(role IN ('admin','analyst')), enabled INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS datasets(id INTEGER PRIMARY KEY, owner INTEGER REFERENCES users(id), name TEXT NOT NULL, path TEXT NOT NULL, rows INTEGER, status TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS models(id INTEGER PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL, metrics TEXT NOT NULL, active INTEGER DEFAULT 0, dataset_id INTEGER REFERENCES datasets(id), created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY, owner INTEGER REFERENCES users(id), model_id INTEGER REFERENCES models(id), text TEXT, category TEXT, confidence REAL, review INTEGER, explanation TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id), action TEXT, details TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS agent_logs(id INTEGER PRIMARY KEY, prediction_id INTEGER REFERENCES predictions(id), employee TEXT, task TEXT, status TEXT, output TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
"""


def connect(path=None):
    """Open SQLite with foreign keys and named columns."""
    path = Path(path or os.environ.get("DB_PATH", str(ROOT / "runtime/supportflow.db")))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=20)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def initialize(path=None):
    """Create schema; seed test accounts from environment and baseline artifact."""
    with connect(path) as db:
        db.executescript(SCHEMA)
        for role in ("admin", "analyst"):
            password = os.environ.get(role.upper() + "_PASSWORD")
            if password:
                db.execute(
                    "INSERT OR IGNORE INTO users(username,password_hash,role) VALUES (?,?,?)",
                    (role, generate_password_hash(password), role),
                )
        if not db.execute("SELECT 1 FROM datasets").fetchone():
            db.execute(
                "INSERT INTO datasets(name,path,rows,status) VALUES (?,?,?,?)",
                (
                    "BANKING77 (official development benchmark)",
                    "data/raw/train.csv",
                    10003,
                    "Approved for local experiments",
                ),
            )
        if not db.execute("SELECT 1 FROM models").fetchone() and (ROOT / "models/metrics.json").exists():
            db.execute(
                "INSERT INTO models(name,path,metrics,active,dataset_id) VALUES (?,?,?,?,1)",
                ("Initial benchmark", "models/model.joblib", (ROOT / "models/metrics.json").read_text(), 1),
            )


def audit(db, uid, action, details=""):
    """Record an action, excluding raw credentials and ticket text."""
    db.execute("INSERT INTO audit(user_id,action,details) VALUES (?,?,?)", (uid, action, str(details)[:500]))
