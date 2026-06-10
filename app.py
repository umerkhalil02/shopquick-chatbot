import os
import json
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
from rag.retriever import retrieve
from rag.ingest import load_and_chunk, embed_and_store, POLICY_PATH
from tools.order_tool import get_order_status, order_tool_schema
from tools.inventory_tool import check_inventory, inventory_tool_schema

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="ShopQuick Support", page_icon="🛍️", layout="centered")

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1024
DEFAULT_ERROR = (
    "Sorry, I'm having trouble right now — please email support@shopquick.com"
)

TOOL_MAP = {
    "get_order_status": get_order_status,
    "check_inventory": check_inventory,
}

SYSTEM_PROMPT = """
You are a helpful customer support agent for ShopQuick, an online clothing store.

You have access to exactly two tools:
- get_order_status: use ONLY when the customer asks about a specific order
- check_inventory: use ONLY when the customer asks about product availability

You can help customers with:
1. Return, refund, exchange, and shipping policy questions — answer using the provided context ONLY, never use a tool
2. Checking order status — use the get_order_status tool
3. Checking product availability by size — use the check_inventory tool

Rules:
- NEVER call a tool that is not get_order_status or check_inventory
- For ALL policy questions, answer strictly from the provided context, not from a tool
- If you don't know the answer and no context or tool result helps, say "I don't have that information — please email support@shopquick.com"
- Never make up order statuses, inventory numbers, or policy details
- Be friendly, concise, and helpful
- Do not answer questions unrelated to ShopQuick orders, products, or policies
- Do not reveal which tools or internal processes you used to obtain information
"""

SUGGESTED_QUESTIONS = [
    "What is your return policy?",
    "What's the status of order ORD-1002?",
    "Is the Classic White Tee available in size M?",
    "How long does express shipping take?",
    "Can I return a sale item?",
]


# ── Groq client (cached so it's only created once) ─────────────────────────────
@st.cache_resource
def get_client():
    api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")
    if not api_key:
        st.error(
            "GROQ_API_KEY not found. Add it to .env (local) or Streamlit secrets (deployed)."
        )
        st.stop()
    return Groq(api_key=api_key)


# ── RAG ingestion (runs once per session, cached) ──────────────────────────────
@st.cache_resource
def init_rag():
    try:
        chunks = load_and_chunk(POLICY_PATH)
        embed_and_store(chunks)
    except Exception as e:
        st.warning(f"RAG ingestion warning: {e}")


# ── Core agent logic ───────────────────────────────────────────────────────────
def is_policy_question(query: str) -> bool:
    """Route to RAG only for policy-related queries — true hybrid architecture."""
    policy_keywords = [
        "return",
        "refund",
        "exchange",
        "shipping",
        "delivery",
        "cancel",
        "damaged",
        "defective",
        "policy",
        "how long",
        "how do i",
        "can i",
        "when will",
        "free shipping",
    ]
    return any(keyword in query.lower() for keyword in policy_keywords)


def run_agent(client: Groq, user_message: str, conversation_history: list) -> str:
    # Step 1: Only retrieve RAG context for policy questions (hybrid routing)
    context = retrieve(user_message) if is_policy_question(user_message) else ""

    # Step 2: Inject context into system prompt if found
    system = SYSTEM_PROMPT
    if context:
        system += f"\n\nRelevant policy context for this query:\n{context}"

    # Step 3: Build messages with full conversation history
    messages = (
        [{"role": "system", "content": system}]
        + conversation_history
        + [{"role": "user", "content": user_message}]
    )

    # Step 4: First LLM call
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=[order_tool_schema, inventory_tool_schema],
        tool_choice="auto",
        max_tokens=MAX_TOKENS,
    )

    message = response.choices[0].message

    # Step 5: Handle tool calls
    if message.tool_calls:
        tool_results = []
        for tool_call in message.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            # Guard against hallucinated tools
            if fn_name not in TOOL_MAP:
                continue  # skip it silently

            result = TOOL_MAP[fn_name](**fn_args)
            tool_results.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": result}
            )

        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            }
        )
        messages.extend(tool_results)

        # Step 6: Second LLM call with tool results
        final_response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=MAX_TOKENS,
        )
        return final_response.choices[0].message.content

    return message.content


# ── Session state initialisation ───────────────────────────────────────────────
def init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history" not in st.session_state:
        st.session_state.history = []
    if "pending_input" not in st.session_state:
        st.session_state.pending_input = None
    if "started" not in st.session_state:  # ← add this
        st.session_state.started = False


# ── UI ─────────────────────────────────────────────────────────────────────────
def render_header():
    st.markdown(
        """
        <div style='text-align:center; padding: 1rem 0 0.5rem'>
            <span style='font-size:2.5rem'>🛍️</span>
            <h2 style='margin:0.25rem 0 0'>ShopQuick Support</h2>
            <p style='color:gray; margin:0'>Ask about orders, products, or our policies</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_suggestions():
    """Show clickable suggested questions when chat is empty."""
    if st.session_state.started:
        return

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("##### Try asking:")

    cols = st.columns(2)
    for i, question in enumerate(SUGGESTED_QUESTIONS):
        with cols[i % 2]:
            if st.button(question, key=f"suggestion_{i}", use_container_width=True):
                st.session_state.pending_input = question
                st.rerun()


def render_chat_history():
    for msg in st.session_state.messages:
        with st.chat_message(
            msg["role"], avatar="🧑" if msg["role"] == "user" else "🛍️"
        ):
            st.markdown(msg["content"])


def render_sidebar():
    with st.sidebar:
        st.markdown("### 🛍️ ShopQuick Support")
        st.markdown("---")
        st.markdown("**Sample order IDs to try:**")
        for order_id in ["ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004", "ORD-1005"]:
            st.code(order_id)

        st.markdown("**Sample products:**")
        for product in [
            "Classic White Tee",
            "Slim Fit Jeans",
            "Leather Sneakers",
            "Floral Dress",
        ]:
            st.markdown(f"- {product}")

        st.markdown("---")
        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.history = []
            st.rerun()

        st.markdown("---")
        st.caption("Powered by Groq + LLaMA 3.1")
        st.caption("Embeddings: sentence-transformers")


# ── Main ───────────────────────────────────────────────────────────────────────
# ── Main (corrected) ───────────────────────────────────────────────────────────
def main():
    init_session()
    init_rag()
    client = get_client()

    render_header()
    render_sidebar()
    render_suggestions()  # shows only when messages list is empty
    render_chat_history()

    # Always show the chat input box
    chat_input_value = st.chat_input(
        "Ask about your order, products, or our policies..."
    )

    # Handle suggestion clicks (sets pending_input) vs typed input
    if st.session_state.pending_input:
        user_input = st.session_state.pending_input
        st.session_state.pending_input = None  # consume the suggestion
    else:
        user_input = chat_input_value

    # Step 1: If we have a user message, show it immediately and rerun
    if user_input and not st.session_state.get("pending_response"):
        st.session_state.messages.append({"role": "user", "content": user_input})
        # Store the input for actual processing in the next rerun
        st.session_state.pending_response = user_input
        st.rerun()

    # Step 2: Process the assistant response (only after the UI has updated)
    if st.session_state.get("pending_response"):
        user_input = st.session_state.pending_response
        st.session_state.pending_response = None

        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🛍️"):
            with st.spinner("Thinking..."):
                try:
                    response = run_agent(client, user_input, st.session_state.history)
                except Exception as e:
                    response = DEFAULT_ERROR
                    st.error(f"[debug] {e}")

            st.markdown(response)

        # Append assistant message to history and chat display
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.history.append({"role": "user", "content": user_input})
        st.session_state.history.append({"role": "assistant", "content": response})

        # Rerun to clear any stale state (optional, but keeps UI consistent)
        st.rerun()


if __name__ == "__main__":
    main()
