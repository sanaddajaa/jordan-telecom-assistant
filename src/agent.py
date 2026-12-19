"""
agent.py
The telecom agent: Gemini decides which tool to use for each message.
The customer's phone comes from the login (session), never from the chat.
If a model hits its limit, is overloaded, or is too slow, the agent switches to the next model.
A guardrail checks that every service code in the answer appears in the search results.
"""
import json
import os
import re
from datetime import date

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.retriever import search
from src.tools import get_customer_info, create_ticket, recommend_bundle, CUSTOMERS_FILE

load_dotenv()

# Fail fast: try each request only once, and never wait more than 30 seconds.
# If a model is overloaded or slow, our own fallback switches to the next model
# instead of the library retrying the same model for minutes.
client = genai.Client(
    http_options=types.HttpOptions(
        timeout=30_000,                                      # milliseconds
        retry_options=types.HttpRetryOptions(attempts=1),    # no automatic retries
    )
)

# Fallback list: try the first model, switch to the next one if it can't answer
MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash-lite").split(",")]

# A service code looks like *116# or *116*1#: a star, then digits and stars, then #
CODE_PATTERN = re.compile(r"\*[0-9*]+#")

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
- Copy service codes EXACTLY, character by character, as they appear in the search results.
- You can only see the logged-in customer's data. If they ask about another phone number, politely refuse.
- If the question is outside our telecom services, or the answer is not in the tool results,
  say so clearly and ALWAYS add that the customer can call customer service on 1234.
- ALWAYS reply in the language of the customer's LATEST message. If the latest message is in English,
  answer in English even if earlier messages or tool results are in Arabic (translate the facts).
  If it is in Jordanian dialect, answer in Jordanian dialect.
- Keep answers short and clear.
- For every new question, call the tools again. Don't answer only from earlier messages.
  If the results don't contain the answer, search again with different words before saying you don't know.
- If the customer asks HOW to check something (balance, minutes, internet), use search_knowledge
  to find the service code AND get_my_account for their current value, and give both.
"""


def should_switch_model(error):
    """True if the error means 'this model can't answer right now, try another one'."""
    text = f"{type(error).__name__} {error}".lower()
    return ("429" in text                # daily or per-minute limit reached
            or "503" in text             # model overloaded
            or "504" in text             # model too slow (deadline exceeded)
            or "timeout" in text         # request took too long
            or "timed out" in text)


class TelecomAgent:
    def __init__(self, phone):
        self.phone = phone              # comes from the login, not from the chat
        self.tool_log = []              # which tools were used for the last message
        self.seen_results = []          # text of every search result in this conversation
        self.tools = self._make_tools()
        self.model_index = 0            # start with the first (best) model
        self.chat = self._new_chat()

    @property
    def current_model(self):
        return MODELS[self.model_index]

    def _new_chat(self, history=None):
        """Start a chat with the current model, optionally keeping earlier messages."""
        return client.chats.create(
            model=self.current_model,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=self.tools,
                temperature=0.2,
            ),
            history=history,
        )

    def _make_tools(self):
        """Build the tools. The phone is fixed here, so Gemini can't choose it."""
        phone = self.phone
        log = self.tool_log
        seen = self.seen_results

        def search_knowledge(query: str) -> dict:
            """Search the telecom knowledge base: service codes (*116# etc.),
            mobile bundle details and home fiber internet prices."""
            log.append("search_knowledge")
            print(f"[search] {query}")
            results = search(query, k=3)
            print("[results] " + " | ".join(f"{r['score']} {r['text'][15:55]}" for r in results))
            for r in results:
                seen.append(r["text"])      # remember for the code guardrail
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

    def _check_codes(self, answer):
        """Guardrail: every service code in the answer must appear exactly in the search results.
        If one doesn't, ask the model once to correct its answer."""
        known_text = " ".join(self.seen_results)
        bad_codes = [c for c in CODE_PATTERN.findall(answer or "") if c not in known_text]
        if not bad_codes:
            return answer

        print(f"[guard] codes not in search results: {bad_codes}. Asking the model to fix it.")
        try:
            fixed = self.chat.send_message(
                f"Check your last answer: the code(s) {', '.join(bad_codes)} do not appear in the "
                "search results. Rewrite the answer using ONLY codes copied exactly from the "
                "search results. Reply with the corrected answer only, in the same language as before."
            )
            print(f"[guard] corrected answer: {fixed.text[:80]}")
            return fixed.text
        except Exception as e:
            print(f"[guard] could not correct ({e}), keeping the first answer")
            return answer

    def ask(self, message):
        """Send one message and return (answer, tools_used).
        If the current model can't answer (limit, overload, timeout), switch to the next one."""
        while True:
            self.tool_log.clear()
            print(f"[ask] model={self.current_model} message={message[:40]}")
            # Save the conversation BEFORE sending. It only has finished turns,
            # so if this model fails halfway, the next model doesn't get a broken history.
            clean_history = list(self.chat.get_history())
            try:
                response = self.chat.send_message(message)
                answer = self._check_codes(response.text)
                return answer, list(self.tool_log)
            except Exception as e:
                out_of_models = self.model_index >= len(MODELS) - 1
                if not should_switch_model(e) or out_of_models:
                    raise
                self.model_index += 1
                print(f"[fallback] {type(e).__name__}: switching to {self.current_model} "
                      f"(keeping {len(clean_history)} earlier messages)")
                self.chat = self._new_chat(clean_history)


# ---- Terminal chat for testing ----
if __name__ == "__main__":
    customers = json.loads(CUSTOMERS_FILE.read_text(encoding="utf-8"))
    print("Log in as:")
    for i, c in enumerate(customers, 1):
        print(f"  {i}. {c['name']} ({c['phone']})")
    choice = int(input("Choose a number: "))
    agent = TelecomAgent(customers[choice - 1]["phone"])
    print(f"\nChat started with {agent.current_model}. Type 'exit' to quit.\n")

    while True:
        message = input("You: ")
        if message.strip().lower() == "exit":
            break
        answer, tools_used = agent.ask(message)
        print(f"Agent: {answer.strip()}")
        print(f"   (tools used: {', '.join(tools_used) or 'none'} | model: {agent.current_model})\n")