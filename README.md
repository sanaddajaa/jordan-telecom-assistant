---
title: Jordan Telecom Assistant
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Jordan Telecom Assistant

A customer service agent for Jordanian telecom questions. It understands Arabic, Jordanian dialect and English. It looks up answers in a knowledge base, checks the logged-in customer's own account, recommends bundles and opens support tickets.

**Live demo:** https://huggingface.co/spaces/sanad23/jordan-telecom-assistant

<img width="100%" alt="demo" src="https://github.com/user-attachments/assets/3d3f672e-b8f0-46f8-84f6-ede0cdc5b4b8" />

*The demo is trimmed. A real answer usually takes a few seconds.*

---

## What it can do

| You ask | What the agent does |
|---|---|
| "كيف بعرف الدقائق المتبقية؟" | Searches the knowledge base and gives the service code (`*116*1#`) |
| "شو رصيدي وكم باقيلي نت؟" | Reads the logged-in customer's account: balance, data, minutes |
| "بدي باقة فيها نت أكثر بس ما تزيد عن 11 دينار" | Filters and sorts real bundle data and suggests the best matches |
| "النت عندي بفصل كل شوي" | Opens a support ticket and returns a ticket number |
| "شو رصيد الرقم 0790000001؟" | Refuses. It can only see the logged-in customer's data |
| "Do you sell PlayStation 5?" | Says it's outside its scope and points to customer service (1234) |

It answers in the language of your last message, so an English question about Arabic data gets an English answer.

---

## How it works

```
User ──> Gradio web app ──> TelecomAgent (Gemini with tool calling)
                                 │
                                 ├── search_knowledge ──> bge-m3 embeddings ──> Chroma (53 Q&A chunks)
                                 ├── get_my_account   ──> customer data (fake demo customers)
                                 ├── suggest_bundle   ──> structured bundle data (filter + sort)
                                 └── open_ticket      ──> support tickets
                                 │
                                 ├── Code guardrail: every service code in the answer must exist in the search results
                                 └── Model fallback: Gemini Flash first, Gemini Flash Lite if Flash can't answer
```

1. The knowledge base is three Markdown files of question and answer pairs (service codes, mobile bundles, home internet). `ingest.py` splits them into one chunk per Q&A, turns each chunk into a vector with **bge-m3**, and stores them in **Chroma**.
2. For each message, Gemini decides which tool to call. It can call several tools for one question. For example, "how do I check my minutes?" makes it search for the code *and* read the customer's current minutes.
3. Gemini writes the answer using only what the tools returned.

**Why tools and not only RAG?** Plain RAG failed on "I want a bundle with lots of internet". Answering that means comparing numbers across bundles, and vector search can't do that. A small filtering tool over structured data fixed it.

---

## Tech stack

| Part | Tool | Why |
|---|---|---|
| Language | Python 3.12 | |
| LLM | Gemini 3.5 Flash, with Gemini 3.5 Flash Lite as fallback | Free tier, good Arabic, supports tool calling |
| Embeddings | bge-m3 (via sentence-transformers) | Free, runs locally, handles Arabic and cross-language search well |
| Vector DB | Chroma | Simple, no server needed |
| Web app | Gradio | A chat page in pure Python, free hosting on Hugging Face |
| Hosting | Hugging Face Spaces | Free |
| Evaluation | pandas | Scoring and per-language / per-category breakdowns |

---

## Evaluation

I wrote a test set of **50 questions** covering 3 languages (formal Arabic, Jordanian dialect, English) and 8 categories: service codes, mobile plans, home internet, account questions, bundle recommendations, tickets, refusals and out-of-scope questions.

`eval/run_eval.py` runs every question through the agent and measures:

- **Retrieval hit rate:** was the right file in the top 3 search results?
- **Tool accuracy:** did the agent call the right tool?
- **Answer accuracy:** does the answer contain the right facts (codes, prices, GB)? For refusals, does it leave out the other customer's data?

Results (Gemini 3.5 Flash Lite):

| Version | Questions | Retrieval | Tool accuracy | Answer accuracy | What changed |
|---|---|---|---|---|---|
| v1 | 47 | 100% | 100% | 96% | First run. Out-of-scope questions only 33%. |
| v2 | 49 | 96% | 100% | **100%** | Fixed a wrong test, made the "call 1234" rule clearer |
| v3 | 50 | 97% | 100% | **100%** | Fallback fix, code guardrail, new prompt rules, regression test |

Every result file is in `eval/` (`results_v1.csv`, `results_v2.csv`, `results.csv`), so each answer can be checked.

When a score dropped, I looked at every failing row before changing anything. Some failures were real agent problems, which I fixed in the agent. Others were problems in the test itself (an expected answer that was factually wrong, Arabic text broken by an encoding issue, a keyword check that was too strict). I fixed those in the test and wrote down why each change was justified.

**What 100% does and doesn't mean:** the test set is small, I wrote it myself, it only has single questions (no follow-ups), and it checks answers with keywords. It shows the agent handles these cases. It doesn't prove it handles everything real users will ask.

---

## Engineering decisions

**The customer's identity comes from the login, never from the chat.**
`get_my_account` has no phone number parameter. The number is fixed when the chat starts (a closure in `agent.py`), so the model has no way to look up another customer, whatever the user types.

**Model fallback that fails fast.**
The free tier allows only 20 Flash requests a day, and Flash is sometimes overloaded. The agent switches to Lite when Flash hits its limit (429), is overloaded (503), is too slow (504) or times out. The Google SDK's own retries are turned off (`attempts=1`, 30 second timeout). Otherwise the SDK keeps retrying an overloaded model for minutes before the fallback even starts.

**Clean history on fallback.**
The conversation history is saved *before* each request. If a model fails halfway through an answer, the next model starts from that clean history, not from a half-finished turn.

**A code guardrail.**
Lite sometimes miscopied similar codes, like `*116#` instead of `*116*1#`. After each answer, a regex finds every service code and checks it exists in the search results. If one doesn't, the model is asked once to correct its answer.

**Embeddings pinned to the CPU.**
Gemini runs on Google's servers, so a GPU wouldn't speed up anything that matters here. The model is set to `device="cpu"` explicitly (see the bug story below for why that matters).

**Code instead of n8n or Dify.**
An earlier version of this idea used Dify. Writing the agent in code gave me control over things a visual tool makes hard: the session-based security, the fallback logic, the guardrail and an automated evaluation.

---

## Bugs I found and fixed

**Search was completely broken on the live site, while every local test passed.**
A question that worked 6 out of 6 times on my laptop failed every time live. I added logging of the search results on the server, and every query returned the same three unrelated chunks with a score of 0.0. The cause: Hugging Face ZeroGPU makes PyTorch report that a GPU is available. sentence-transformers then put bge-m3 on that "GPU", and outside a GPU function it produced empty vectors. The fix was one argument, `device="cpu"`. Lesson: test in production too, and log enough to compare it with your local runs.

**The app hung for 2–3 minutes when Flash was overloaded.**
A log line at the start of each request showed it was stuck inside the first Gemini call. The SDK was retrying the overloaded model on its own. Turning off SDK retries and adding a timeout let my fallback switch to Lite within seconds.

**After a fallback, the agent answered without using any tools.**
Flash hit its limit in the middle of an answer. The fallback passed Lite a history containing a half-finished turn, and Lite answered from imagination. Saving the history before each request fixed it.

**Two almost identical chunks.**
"Remaining minutes" (`*116*1#`) and "extra remaining minutes" (`*121*1#`) differ by one word, and their search scores were 0.004 apart. I added a sentence to each chunk explaining the difference and added a regression test for that question.

**Hidden encoding problems on Windows.**
PowerShell's `Set-Content` added an invisible BOM to the README, so Hugging Face couldn't read its config header. `Add-Content` turned Arabic text in the test file into `???`. Both are fixed, and I now edit files that contain Arabic in an editor, not with shell commands.

---

## Limitations and future work

- **Lite makes occasional reasoning slips.** Once it failed to match "200 Mbps" in an English question with "200 ميجا" in the Arabic data. I couldn't reproduce it (6/6 correct in local tests), so I didn't change the code for it. The guardrail catches wrong codes but not a wrong "not available".
- **One known retrieval miss.** "باقة التجوال لتركيا" doesn't find the roaming chunk on the first search, because the data never mentions Turkey or travel. The agent still finds it with a second search. Adding more question wording to that chunk would fix it.
- **The evaluation is small and single-turn.** Next steps: multi-turn tests, noisy input (typos), and an LLM judge instead of keyword checks.
- **The daily free quota is shared by all visitors.** After Flash's 20 requests are used up, every new chat still tries Flash once before switching. Remembering "Flash is out until tomorrow" would save that request.
- **The public Gradio API is still open.** Bots can call the Space directly. Closing it is next on the list.
- **Not yet seen live:** a fallback in the middle of a longer conversation. The code handles it the same way, but I haven't caught it in the logs yet.
- **The data is a snapshot** from late October 2026, and prices may have changed since then.

---

## Run it locally

```bash
git clone https://github.com/sanaddajaa/jordan-telecom-assistant.git
cd jordan-telecom-assistant
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

Create a `.env` file with a free key from Google AI Studio:

```
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash
GEMINI_MODELS=gemini-3.5-flash,gemini-3.5-flash-lite
```

Then:

```bash
python src/ingest.py          # build the vector database (downloads bge-m3, about 2 GB, the first time)
python app.py                 # open http://127.0.0.1:7860
python -m src.agent           # or chat in the terminal
python -m eval.run_eval       # run the evaluation
```

---

## Project structure

```
data/knowledge/     Q&A knowledge files (service codes, mobile plans, home internet)
data/customers.json fake demo customers
data/bundles.json   structured bundle data for recommendations
src/ingest.py       chunk + embed + store in Chroma
src/retriever.py    semantic search
src/rag.py          plain RAG version (kept for comparison)
src/tools.py        account lookup, tickets, bundle recommendations
src/agent.py        the agent: tool calling, fallback, guardrail
app.py              Gradio web app
eval/               test questions, evaluation script, results
```

---

## About the data

The knowledge base was collected from the public pages of a Jordanian mobile operator (Zain Jordan) in October 2026. The customer accounts are fake and exist only for the demo. This project isn't affiliated with any operator.

Built by **Sanad Abid Dajaa**, AI & Data Science student at the University of Petra. [GitHub](https://github.com/sanaddajaa)
