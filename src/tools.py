"""
tools.py
Functions the agent can call: look up a (fake) customer and open support tickets.
The docstrings and type hints matter: Gemini reads them to decide when to use each tool.
"""
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUSTOMERS_FILE = ROOT / "data" / "customers.json"
TICKETS_FILE = ROOT / "data" / "tickets.json"


def _clean_phone(phone):
    """Turn '+962 79 000 0001' or '962790000001' into '0790000001'."""
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if digits.startswith("962"):
        digits = "0" + digits[3:]
    return digits


def get_customer_info(phone: str) -> dict:
    """Get a customer's plan, balance (JOD), remaining data (GB), remaining minutes
    and renewal date using their phone number. Use this when the customer asks
    about THEIR OWN line, balance, usage or plan."""
    phone = _clean_phone(phone)
    customers = json.loads(CUSTOMERS_FILE.read_text(encoding="utf-8"))
    for customer in customers:
        if customer["phone"] == phone:
            return customer
    return {"error": "No customer found with this phone number."}


def create_ticket(phone: str, issue: str) -> dict:
    """Open a support ticket for a customer's complaint or technical problem.
    Use this when the customer reports a problem that cannot be solved by information alone."""
    tickets = []
    if TICKETS_FILE.exists():
        tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))

    ticket_id = f"TKT-{1001 + len(tickets)}"
    tickets.append({
        "ticket_id": ticket_id,
        "phone": _clean_phone(phone),
        "issue": issue,
        "status": "open",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    TICKETS_FILE.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ticket_id": ticket_id, "message": "Ticket created. The technical team will contact the customer within 24 hours."}


if __name__ == "__main__":
    print(get_customer_info("0790000002"))
    print(get_customer_info("+962 79 000 0001"))
    print(get_customer_info("0799999999"))
    print(create_ticket("0790000004", "الفايبر بفصل كل شوي"))