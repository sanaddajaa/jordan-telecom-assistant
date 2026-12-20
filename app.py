"""
app.py
Web chat for the Jordan Telecom Assistant (Gradio).
Run: python app.py
"""
import json
from pathlib import Path

import gradio as gr

# Hugging Face ZeroGPU needs at least one @spaces.GPU function to start.
# This one is never called, so it uses no GPU time. On your laptop the
# "spaces" library isn't installed, so this part is simply skipped.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        pass
except ImportError:
    print("'spaces' library not found, skipping ZeroGPU setup (normal on a laptop)")

# On a fresh server (like Hugging Face) the vector database doesn't exist yet,
# so build it first. This must run BEFORE importing the agent, because
# the agent imports the retriever, which opens the database right away.
ROOT = Path(__file__).resolve().parent
if not (ROOT / "chroma_db").exists():
    from src.ingest import main as build_database
    build_database()

from src.agent import TelecomAgent
from src.tools import CUSTOMERS_FILE

customers = json.loads(CUSTOMERS_FILE.read_text(encoding="utf-8"))
login_choices = [f"{c['name']} ({c['phone']})" for c in customers]


def login(choice):
    """Start a fresh agent for the chosen demo customer and clear the chat."""
    phone = choice.split("(")[-1].strip(")")
    return TelecomAgent(phone), []


def respond(message, history, agent):
    """Send the message to the agent and add the answer to the chat."""
    if not message.strip():
        return "", history
    try:
        answer, tools_used = agent.ask(message)
        answer += f"\n\n*🔧 Tools used: {', '.join(tools_used) or 'none'} | model: {agent.current_model}*"
    except Exception as e:
        if "503" in str(e) or "429" in str(e) or "504" in str(e):
            answer = "⚠️ The AI service is busy right now. Please try again in a minute."
        else:
            answer = f"⚠️ Something went wrong: {e}"
        print(f"[error] {e}")
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return "", history


with gr.Blocks(title="Jordan Telecom Assistant") as demo:
    gr.Markdown(
        "# 📱 Jordan Telecom Assistant\n"
        "AI customer service agent that speaks **Arabic, Jordanian dialect and English**. "
        "It answers from a knowledge base (RAG) and uses tools to check your account, "
        "recommend bundles and open support tickets.\n\n"
        "*Demo only: customer accounts are fake.*"
    )

    agent_state = gr.State()
    login_box = gr.Dropdown(login_choices, value=login_choices[0],
                            label="Logged in as (demo customer)")
    gr.HTML("""
    <style>
      #chat p, #chat li, #chat span {
        unicode-bidi: plaintext;   /* each paragraph picks its own direction */
        text-align: start;         /* Arabic aligns right, English aligns left */
      }
    </style>
    """)
    chatbot = gr.Chatbot(height=450, label="Chat", elem_id="chat")
    message_box = gr.Textbox(placeholder="اكتب سؤالك هون... / Type your question...",
                             label="Your message")

    gr.Examples(
        examples=[
            "شو رصيدي وكم باقيلي نت؟",
            "كيف بعرف الدقائق المتبقية؟",
            "بدي باقة فيها نت أكثر",
            "النت عندي بفصل كل شوي",
            "How much is the Fiber 200 Mbps plan?",
        ],
        inputs=message_box,
    )

    # Log in when the page opens, and again whenever the dropdown changes
    demo.load(login, inputs=login_box, outputs=[agent_state, chatbot], api_visibility="private")
    login_box.change(login, inputs=login_box, outputs=[agent_state, chatbot], api_visibility="private")

    # Send on Enter
    message_box.submit(respond, inputs=[message_box, chatbot, agent_state],
                       outputs=[message_box, chatbot], api_visibility="private")


if __name__ == "__main__":
    demo.launch()