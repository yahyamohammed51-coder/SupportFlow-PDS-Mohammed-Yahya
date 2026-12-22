"""Tests for quality, model inference, authentication, isolation and workflow."""

import json
import joblib
import pandas as pd
import pytest
from src.utils.config import ROOT
from src.data.ingestion import load, validate, normalize
from src.models.training import score_text
from app.app import create_app
from app.db import connect


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "testadminlong1")
    monkeypatch.setenv("ANALYST_PASSWORD", "testanalystlong1")
    return create_app({"TESTING": True, "SECRET_KEY": "test-secret-only", "DATABASE": str(tmp_path / "test.db")})


def signin(client, name, pw):
    client.get("/login")
    with client.session_transaction() as s:
        csrf = s["csrf"]
    return client.post("/login", data={"username": name, "password": pw, "csrf": csrf}, follow_redirects=True)


def token(client):
    client.get("/")
    with client.session_transaction() as s:
        return s["csrf"]


def test_validation():
    with pytest.raises(ValueError):
        validate(pd.DataFrame({"bad": [1]}))
    d, r = validate(pd.DataFrame({"text": ["A card", " a card ", None], "category": ["a", "a", "a"]}))
    assert len(d) == 1 and r["missing"]["text"] == 1


def test_redaction():
    assert "[email]" in normalize("a test@example.com")


def test_no_leakage():
    tr, te, q = load()
    assert len(set(tr.text) & set(te.text)) == 0 and tr.category.nunique() == 77 and te.category.nunique() == 77


def test_model_metrics():
    m = json.loads((ROOT / "models/metrics.json").read_text())
    assert m["test"]["macro_f1"] >= 0.7 and len(m["comparison"]) == 3


def test_predict_stability():
    p = joblib.load(ROOT / "models/model.joblib")
    a = score_text(p, "my card payment has been charged twice")
    b = score_text(p, "my card payment has been charged twice")
    assert a == b and 0 <= a["confidence"] <= 1 and len(a["top3"]) == 3


def test_login_failure(app):
    c = app.test_client()
    r = signin(c, "admin", "wrong")
    assert b"Invalid username" in r.data


def test_role_and_csrf(app):
    c = app.test_client()
    assert signin(c, "analyst", "testanalystlong1").status_code == 200
    assert (
        c.get("/users").status_code == 403
        and c.get("/models").status_code == 403
        and c.get("/audit").status_code == 403
    )
    assert c.post("/predict", data={"text": "card charged twice"}).status_code == 400


def test_prediction_isolation_and_agents(app):
    a = app.test_client()
    signin(a, "admin", "testadminlong1")
    assert (
        a.post(
            "/api/predict", json={"text": "my card payment was charged twice"}, headers={"X-CSRF-Token": token(a)}
        ).status_code
        == 200
    )
    b = app.test_client()
    signin(b, "analyst", "testanalystlong1")
    assert b"my card payment was charged twice" not in b.get("/history").data
    assert b"Case 1" not in b.get("/agents").data
    assert (
        b.post("/api/predict", json={"text": "I lost my card"}, headers={"X-CSRF-Token": token(b)}).status_code == 200
    )
    assert b"i lost my card" in b.get("/history").data
    assert b.get("/reports/csv").status_code == 200 and b.get("/reports/pdf").data.startswith(b"%PDF")
    with connect(app.config["DATABASE"]) as db:
        assert db.execute("SELECT COUNT(*) FROM agent_logs").fetchone()[0] == 16


def test_dashboard_pages(app):
    c = app.test_client()
    signin(c, "admin", "testadminlong1")
    for p in [
        "/",
        "/predict",
        "/history",
        "/agents",
        "/datasets",
        "/models",
        "/users",
        "/audit",
        "/insights",
        "/profile",
        "/chart/importance",
    ]:
        assert c.get(p).status_code == 200


def test_batch(app):
    import io

    c = app.test_client()
    signin(c, "analyst", "testanalystlong1")
    r = c.post(
        "/predict/batch",
        data={"csrf": token(c), "file": (io.BytesIO(b"text\nMy card was lost\nPayment charged twice\n"), "sample.csv")},
    )
    assert r.status_code == 200 and b"Case #2" in r.data
