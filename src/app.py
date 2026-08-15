# ============================================================
# Portfolio KPI Cards
# ============================================================
import streamlit as st
st.markdown("### 📈 Portfolio Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="💰 Total Market Value",
        value="₹1.28 Cr",
        delta="+2.4%"
    )

with col2:
    st.metric(
        label="📄 Total Bonds",
        value="300",
        delta="+12"
    )

with col3:
    st.metric(
        label="📊 Avg Yield",
        value="7.86%",
        delta="+0.21%"
    )

with col4:
    st.metric(
        label="⚠ Portfolio Risk",
        value="Medium",
        delta="Stable"
    )

st.divider()

# app.py — Streamlit Chat UI for Bond Risk AI Agent

import os
import sys
import uuid

# Ensure src is in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import streamlit as st

from agent import build_agent, stream_agent


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="BondRisk AI | Portfolio Risk Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Custom CSS — Professional Dark Theme
# ============================================================

st.markdown(
    """
    <style>
    /* Header */
    .main-header {
        background: linear-gradient(135deg, #1f6feb 0%, #388bfd 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        text-align: center;
    }
    .main-header h1 {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #cdd9e5;
        font-size: 1rem;
        margin: 6px 0 0 0;
    }

    /* Sidebar badges */
    .tool-badge {
        background-color: #21262d;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 6px 10px;
        margin: 3px 0;
        font-size: 0.8rem;
        color: #8b949e;
    }

    /* Status indicator */
    .status-online {
        display: inline-block;
        width: 10px;
        height: 10px;
        background-color: #3fb950;
        border-radius: 50%;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Initialize Session State
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "agent" not in st.session_state:
    st.session_state.agent = None

if "agent_ready" not in st.session_state:
    st.session_state.agent_ready = False

if "agent_error" not in st.session_state:
    st.session_state.agent_error = None


# ============================================================
# Load Agent (cached)
# ============================================================

@st.cache_resource(show_spinner=False)
def load_agent():
    """Build and cache the LangGraph agent."""
    return build_agent()


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown("## 📊 BondRisk AI")
    st.markdown(
        '<span class="status-online"></span> **Agent Online**',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Portfolio stats section
    st.markdown("### 🗃️ Data Sources")
    st.markdown(
        """
        <div class="tool-badge">📄 bond_portfolio_data.csv</div>
        <div class="tool-badge">📈 yield_curve_history.csv</div>
        <div class="tool-badge">🎲 monte_carlo_scenarios.csv</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 🛠️ Available Tools")

    tools_info = [
        ("📋", "Portfolio Summary"),
        ("⏱️", "Top Duration Bonds"),
        ("💰", "Top Yield Bonds"),
        ("🏷️", "Credit Rating Distribution"),
        ("🏭", "Sector Analysis"),
        ("🏢", "Issuer Analysis"),
        ("⚠️", "Bond Risk Analysis"),
        ("📊", "Portfolio Risk Summary"),
        ("🧪", "Stress Test Analysis"),
    ]

    for icon, name in tools_info:
        st.markdown(
            f'<div class="tool-badge">{icon} {name}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 💬 Quick Questions")

    quick_questions = [
        "Show portfolio summary",
        "Which are the riskiest bonds?",
        "Run stress test analysis",
        "Show sector analysis",
        "Top 10 high yield bonds",
        "What is the credit rating breakdown?",
    ]

    for q in quick_questions:
        if st.button(q, key=f"quick_{q}"):
            st.session_state.quick_input = q

    st.markdown("---")

    # Clear chat
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    st.markdown("---")
    st.markdown(
        "<small style='color:#8b949e;'>Powered by Groq + LangGraph</small>",
        unsafe_allow_html=True,
    )


# ============================================================
# Main Header
# ============================================================

st.markdown(
    """
    <div class="main-header">
        <h1>📊 BondRisk AI Agent</h1>
        <p>Fixed Income Portfolio Risk Analysis | Powered by Groq + LangGraph</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Initialize Agent
# ============================================================

if not st.session_state.agent_ready:
    with st.spinner("🔄 Initializing AI Agent..."):
        try:
            st.session_state.agent = load_agent()
            st.session_state.agent_ready = True
        except EnvironmentError as e:
            st.session_state.agent_error = str(e)
        except Exception as e:
            st.session_state.agent_error = f"Unexpected error: {e}"

# Show error if agent failed to load
if st.session_state.agent_error:
    st.error(
        f"""
        **⚠️ Agent could not be initialized.**

        {st.session_state.agent_error}

        **Fix:** Add your Groq API key to the `.env` file in the project root:
        ```
        GROQ_API_KEY=gsk_your-groq-key-here
        ```
        Then restart the app.
        """
    )
    st.stop()


# ============================================================
# Chat History Display
# ============================================================

# Welcome message if no history
if not st.session_state.messages:
    with st.chat_message("assistant", avatar="📊"):
        st.markdown(
            """
            👋 **Welcome to BondRisk AI!**

            I'm your intelligent bond portfolio risk analyst. I have access to your complete bond portfolio data.

            Here's what I can help you with:
            - **Portfolio Overview** — Summary stats, total value, average yield/duration
            - **Risk Analysis** — Risk scores, risk levels per bond, portfolio risk summary
            - **Stress Testing** — How your portfolio performs under ±50/100/200 bps rate shocks
            - **Credit Analysis** — Rating distribution, credit quality breakdown
            - **Sector & Issuer** — Concentration analysis, top issuers

            **Try asking:** *"What is the overall portfolio risk?"* or *"Show me the top 10 riskiest bonds."*
            """
        )

# Display existing chat history
for msg in st.session_state.messages:
    avatar = "🧑" if msg["role"] == "user" else "📊"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])


# ============================================================
# Chat Input Handler
# ============================================================

# Check for quick question button press
quick_input = st.session_state.pop("quick_input", None)

# Get user input from chat box or quick button
user_input = st.chat_input(
    "Ask about your bond portfolio... (e.g. 'What are the riskiest bonds?')"
)

# Prefer quick button input if set
if quick_input:
    user_input = quick_input

if user_input and st.session_state.agent_ready:

    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Display user message
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    # Get and display agent response
    with st.chat_message("assistant", avatar="📊"):
        response_placeholder = st.empty()
        full_response = ""

        try:
            # Stream the response
            for chunk in stream_agent(
                st.session_state.agent,
                user_input,
                thread_id=st.session_state.thread_id,
            ):
                full_response = chunk
                response_placeholder.markdown(full_response + "▌")

            # Final response without cursor
            response_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"❌ Error: {str(e)}"
            response_placeholder.error(full_response)

    # Add assistant response to history
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )
