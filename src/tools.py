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
BUNDLES_FILE = ROOT / "data" / "bundles.json"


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


def recommend_bundle(min_data_gb: float = 0, max_price_jod: float = 1000,
                     line_type: str = "any", sort_by: str = "price") -> dict:
    """Recommend mobile bundles that match the customer's needs.
    min_data_gb: the least internet (GB) the customer wants.
    max_price_jod: the most the customer wants to pay per month (JOD, before tax).
    line_type: 'prepaid', 'postpaid', or 'any'.
    sort_by: 'price' (cheapest first) or 'data' (most internet first).
    Use this when the customer asks which bundle to choose, wants more internet,
    or wants a cheaper bundle."""
    bundles = json.loads(BUNDLES_FILE.read_text(encoding="utf-8"))

    matches = [
        b for b in bundles
        if b["data_gb"] >= min_data_gb
        and b["price_jod"] <= max_price_jod
        and (line_type == "any" or b["line_type"] == line_type)
    ]

    if sort_by == "data":
        matches.sort(key=lambda b: b["data_gb"], reverse=True)
    else:
        matches.sort(key=lambda b: b["price_jod"])

    if not matches:
        return {"error": "No bundle matches these needs. Try a higher budget or less data."}
    return {"bundles": matches[:3]}

if __name__ == "__main__":
    print(get_customer_info("0790000002"))
    print(get_customer_info("+962 79 000 0001"))
    print(get_customer_info("0799999999"))
    print(create_ticket("0790000004", "الفايبر بفصل كل شوي"))
    print(recommend_bundle(min_data_gb=30))
    print(recommend_bundle(max_price_jod=12, sort_by="data", line_type="prepaid"))
    print(recommend_bundle(min_data_gb=500))