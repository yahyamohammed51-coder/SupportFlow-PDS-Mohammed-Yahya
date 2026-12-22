"""Eight original SupportFlow roles: auditable workflow, optional external notification."""

import json
import os
import urllib.request
from src.utils.config import ROOT

ROLES = json.loads((ROOT / "config/agents.json").read_text())


def workflow(db, pid, result):
    """Produce eight honest artifacts from a classified query; no fabricated resolution."""
    category = result["category"].replace("_", " ")
    conf = result["confidence"]
    review = result["review"]
    terms = ", ".join(result["evidence"]) or "No informative known token"
    outputs = {
        "EMP-01": f"Case {pid}: seven worker artifacts inspected; {'human review required' if review else 'route suggested'}; no customer action taken.",
        "EMP-02": f"Normalized input and assigned case {pid}. Contact details not required.",
        "EMP-03": f"Trained model suggests {category}; confidence {conf:.1%}. Evidence: {terms}.",
        "EMP-04": "No institution-specific policy supplied. Refer to approved support knowledge base; never request PIN or credentials.",
        "EMP-05": f"Draft for human review: Thank you for contacting support about {category}. A specialist can review your issue using secure channels. Please do not share confidential information.",
        "EMP-06": (
            "Escalate to a human reviewer because confidence is below threshold or vocabulary is unknown."
            if review
            else f"Suggest specialist queue: {category}."
        ),
        "EMP-07": "Draft avoids a promised refund or completed resolution. Human approval still required.",
        "EMP-08": f"One ticket processed; suggested intent {category}. No CSAT or resolution time is available.",
    }
    for r in ROLES[1:] + ROLES[:1]:
        db.execute(
            "INSERT INTO agent_logs(prediction_id,employee,task,status,output) VALUES(?,?,?,?,?)",
            (pid, r["id"] + " " + r["name"], r["output"], "Completed", outputs[r["id"]]),
        )


def send_daily(db):
    """Send aggregate-only daily report to optional Apps Script webhook; no ticket content."""
    url = os.environ.get("SHEET_WEBHOOK_URL", "")
    key = os.environ.get("BRIDGE_SECRET", "")
    if not url or not key:
        return {"status": "Not configured", "detail": "Set optional Sheet webhook and bridge secret"}
    if not url.startswith("https://script.google.com/macros/s/") or not url.endswith("/exec"):
        raise ValueError("Expected Apps Script HTTPS deployment")
    rows = [
        dict(r)
        for r in db.execute(
            "SELECT employee, COUNT(*) AS runs FROM agent_logs WHERE created>=date('now') GROUP BY employee"
        )
    ]
    req = urllib.request.Request(
        url,
        data=json.dumps({"key": key, "rows": rows}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.load(resp)
    if not result.get("ok"):
        raise RuntimeError("Bridge rejected report")
    return result
