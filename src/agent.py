"""
agent.py
The telecom agent: Gemini decides which tool to use for each message.
The customer's phone comes from the login (session), never from the chat.
"""
import json
import os
from datetime import date

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.retriever import search
from src.tools import get_customer_info, create_ticket, recommend_bundle, CUSTOMERS_FILE

load_dotenv()
client = genai.Client()
MODEL = os.getenv("GEMINI_MODEL")

SYSTEM_PROMPT = f"""You are a customer service agent for a Jordanian telecom company.
Today's date is {date.today()}. The customer is already logged in.

How to work:
- General questions (service codes, bundle details, home internet prices) -> use search_knowledge.
- Questions about the customer's OWN balance, internet, minutes, plan or renewal -> use get_my_account.
- The customer wants a bundle suggestion, more internet, or a cheaper bundle -> use recommend_bundle.
  Before recommending, call get_my_account to see their current plan and data left.
  If they ask for a "better" or "best" bundle without details, suggest bundles with MORE data than
  their current plan (use min_data_gb), and don't suggest the plan they already have.
  Only suggest Zain Basic+ if they want the cheapest line with almost no internet.
- The customer reports a problem you cannot fix with information -> use open_ticket.

Rules:
- Only use facts from tool results. Never invent prices, codes or numbers.
- You can only see the logged-in customer's data. If they ask about another phone number, politely refuse.
- If you don't know, say so and suggest calling customer service on 1234.
- ALWAYS reply in the language of the customer's LATEST message. If the latest message is in English,
  answer in English even if earlier messages or tool results are in Arabic (translate the facts).
  If it is in Jordanian dialect, answer in Jordanian dialect.
- Keep answers short and clear.
"""


class TelecomAgent:
    def __init__(self, phone):
        self.phone = phone              # comes from the login, not from the chat
        self.tool_log = []              # which tools were used for the last message
        self.chat = client.chats.create(
            model=MODEL,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=self._make_tools(),
                temperature=0.2,
            ),
        )

    def _make_tools(self):
        """Build the tools. The phone is fixed here, so Gemini can't choose it."""
        phone = self.phone
        log = self.tool_log

        def search_knowledge(query: str) -> dict:
            """Search the telecom knowledge base: service codes (*116# etc.),
            mobile bundle details and home fiber internet prices."""
            log.append("search_knowledge")
            results = search(query, k=3)
            return {"results": [{"text": r["text"], "source": r["source"]} for r in results]}

        def get_my_account() -> dict:
            """Get the logged-in customer's plan, balance (JOD), remaining data (GB),
            remaining minutes and renewal date."""
            log.append("get_my_account")
            return get_customer_info(phone)

        def open_ticket(issue: str) -> dict:
            """Open a support ticket for the logged-in customer's problem or complaint.
            issue: a short description of the problem."""
            log.append("open_ticket")
            return create_ticket(phone, issue)

        def suggest_bundle(min_data_gb: float = 0, max_price_jod: float = 1000,
                           line_type: str = "any", sort_by: str = "price") -> dict:
            """Recommend mobile bundles.
            min_data_gb: the least internet (GB) the customer wants.
            max_price_jod: the most the customer wants to pay per month (JOD).
            line_type: 'prepaid', 'postpaid', or 'any'.
            sort_by: 'price' (cheapest first) or 'data' (most internet first)."""
            log.append("recommend_bundle")
            return recommend_bundle(min_data_gb, max_price_jod, line_type, sort_by)

        return [search_knowledge, get_my_account, open_ticket, suggest_bundle]

    def ask(self, message):
        """Send one message and return (answer, tools_used)."""
        self.tool_log.clear()
        response = self.chat.send_message(message)
        return response.text, list(self.tool_log)


# ---- Terminal chat for testing ----
if __name__ == "__main__":
    customers = json.loads(CUSTOMERS_FILE.read_text(encoding="utf-8"))
    print("Log in as:")
    for i, c in enumerate(customers, 1):
        print(f"  {i}. {c['name']} ({c['phone']})")
    choice = int(input("Choose a number: "))
    agent = TelecomAgent(customers[choice - 1]["phone"])
    print("\nChat started. Type 'exit' to quit.\n")

    while True:
        message = input("You: ")
        if message.strip().lower() == "exit":
            break
        answer, tools_used = agent.ask(message)
        print(f"Agent: {answer.strip()}")
        print(f"   (tools used: {', '.join(tools_used) or 'none'})\n")