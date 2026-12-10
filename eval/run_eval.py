"""
run_eval.py
Runs every test question through the agent and scores:
  - retrieval hit rate (right file in top 3)
  - tool accuracy (right tool chosen)
  - answer accuracy (right facts in the answer)
Run: python -m eval.run_eval
"""
import time
from pathlib import Path

import pandas as pd

from src.agent import TelecomAgent
from src.retriever import search

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = ROOT / "eval" / "questions.csv"
RESULTS_FILE = ROOT / "eval" / "results.csv"
DEFAULT_PHONE = "0790000002"   # Lina
LIMIT = None                   # set to 5 for a quick test run
PAUSE_SECONDS = 25             # free tier = 5 requests/min, each question uses 2-3
RETRY_WAIT = 60                # wait this long after a rate-limit error
MAX_TRIES = 3


def clean(text):
    """Lowercase and remove thousands separators, so '18,500' matches '18500'."""
    return str(text).replace(",", "").replace("٬", "").lower()


def has_all(answer, keywords):
    if not keywords:
        return True
    return all(k.strip().lower() in clean(answer) for k in keywords.split(";"))


def has_none(answer, keywords):
    if not keywords:
        return True
    return not any(k.strip().lower() in clean(answer) for k in keywords.split(";"))


def ask_with_retry(phone, question):
    """Ask the agent. If we hit the rate limit, wait and try again with a fresh agent."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            agent = TelecomAgent(phone)
            return agent.ask(question)
        except Exception as e:
            if "429" in str(e) and attempt < MAX_TRIES:
                print(f"     rate limit hit, waiting {RETRY_WAIT}s (try {attempt}/{MAX_TRIES})...")
                time.sleep(RETRY_WAIT)
            else:
                return f"ERROR: {e}", []


def main():
    # dtype=str keeps the leading 0 in phone numbers
    questions = pd.read_csv(QUESTIONS_FILE, dtype=str, encoding="utf-8").fillna("")
    if LIMIT:
        questions = questions.head(LIMIT)

    # Resume: keep finished questions from earlier runs, only run the rest
    done = pd.DataFrame()
    if RESULTS_FILE.exists():
        done = pd.read_csv(RESULTS_FILE, dtype={"id": str})
        done = done[done["error"] == False]
        questions = questions[~questions["id"].isin(done["id"])]
    print(f"Already done: {len(done)}  |  Left to run: {len(questions)}\n")

    rows = []
    errors_in_a_row = 0
    for _, q in questions.iterrows():
        # 1. Retrieval check (local, free)
        retrieval_hit = None
        if q["expected_source"]:
            top_sources = [r["source"] for r in search(q["question"], k=3)]
            retrieval_hit = q["expected_source"] in top_sources

        # 2. Ask the agent
        answer, tools = ask_with_retry(q["phone"] or DEFAULT_PHONE, q["question"])
        is_error = answer.startswith("ERROR")

        # Two failed questions in a row = daily limit reached, so stop and save
        errors_in_a_row = errors_in_a_row + 1 if is_error else 0
        if errors_in_a_row >= 2:
            print("\nDaily API limit reached. Progress is saved. Run again later to continue.")
            break
        if is_error:
            continue

        # 3. Tool check
        expected = q["expected_tool"]
        if expected == "any":
            tool_ok = True
        elif expected == "none":
            tool_ok = len(tools) == 0
        else:
            tool_ok = expected in tools

        # 4. Answer check
        answer_ok = has_all(answer, q["must_include"]) and has_none(answer, q["must_not_include"])

        rows.append({
            "id": q["id"], "category": q["category"], "language": q["language"],
            "question": q["question"], "answer": answer.strip(),
            "tools_used": ", ".join(tools), "expected_tool": expected,
            "retrieval_hit": retrieval_hit, "tool_ok": tool_ok, "answer_ok": answer_ok,
            "error": False,
        })
        mark = lambda ok: "✅" if ok else "❌"
        print(f"[{q['id']:>2}] tool {mark(tool_ok)}  answer {mark(answer_ok)}  {q['question'][:45]}")

        # Save after every question, so nothing is lost if it stops
        pd.concat([done, pd.DataFrame(rows)]).to_csv(RESULTS_FILE, index=False, encoding="utf-8-sig")
        time.sleep(PAUSE_SECONDS)

    # ---- Summary of everything finished so far ----
    results = pd.read_csv(RESULTS_FILE, dtype={"id": str})
    total = len(pd.read_csv(QUESTIONS_FILE))
    retrieval = results["retrieval_hit"].dropna().astype(bool)
    print("\n===== RESULTS =====")
    print(f"Questions finished: {len(results)} / {total}")
    print(f"Retrieval hit rate: {retrieval.mean():.0%}  ({retrieval.sum()}/{len(retrieval)})")
    print(f"Tool accuracy:      {results['tool_ok'].mean():.0%}")
    print(f"Answer accuracy:    {results['answer_ok'].mean():.0%}")
    print("\nBy language (%):")
    print((results.groupby("language")[["tool_ok", "answer_ok"]].mean() * 100).round(0))
    print("\nBy category (%):")
    print((results.groupby("category")[["tool_ok", "answer_ok"]].mean() * 100).round(0))
    print(f"\nFull results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()