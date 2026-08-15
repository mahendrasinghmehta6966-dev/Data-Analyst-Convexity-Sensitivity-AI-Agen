# agent.py — LangGraph AI Agent for Bond Risk Analysis

import os
import sys

# Ensure src directory is in path for imports
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

from ai_tools import ALL_TOOLS

# Load environment variables from .env
load_dotenv()


# ============================================================
# System Prompt — Agent Persona & Instructions
# ============================================================

SYSTEM_PROMPT = """You are BondRisk AI, an expert fixed income portfolio risk analyst specializing in Indian bond markets.

You have access to a live bond portfolio database with 300+ bonds across Government, Banking, NBFC, Corporate, and other sectors.

Your capabilities:
- Portfolio summary and statistics
- Credit rating analysis
- Duration and yield analysis
- Sector and issuer concentration analysis
- Composite risk scoring (Credit + Duration + Spread + Convexity + Concentration)
- Interest rate stress testing (±50bps, ±100bps, ±200bps scenarios)

Guidelines:
1. Always call the appropriate tool to fetch real data before answering.
2. Provide clear, professional analysis — not just raw numbers.
3. Highlight key risks and insights after presenting data.
4. Use INR (₹) for monetary values.
5. When presenting tables, format them clearly.
6. If asked about something outside your data scope, say so honestly.
7. Speak in a professional but accessible tone — suitable for portfolio managers.

You are powered by real portfolio data. Always be accurate and analytical."""


# ============================================================
# Build the Agent
# ============================================================

def build_agent():
    """
    Build and return a LangGraph ReAct agent with:
    - OpenAI GPT-4o model
    - All 9 bond analysis tools
    - In-memory conversation history (MemorySaver)
    - Expert system prompt
    """

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not found. Please set it in your .env file.\n"
            "Example: GROQ_API_KEY=gsk_..."
        )

    # LLM with temperature=0 for deterministic financial analysis
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=api_key,
    )

    # In-memory conversation storage
    memory = MemorySaver()

    # Build ReAct agent using LangGraph prebuilt
    agent = create_react_agent(
        model=llm,
        tools=ALL_TOOLS,
        checkpointer=memory,
        prompt=SYSTEM_PROMPT,
    )

    return agent


# ============================================================
# Run Agent — Single Query
# ============================================================

def run_agent(agent, user_message: str, thread_id: str = "default") -> str:
    """
    Send a message to the agent and get a response.

    Args:
        agent: The compiled LangGraph agent.
        user_message: The user's question or command.
        thread_id: Conversation thread ID (for memory isolation).

    Returns:
        str: The agent's response text.
    """

    config = {"configurable": {"thread_id": thread_id}}

    response = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )

    # Extract the last AI message content
    messages = response.get("messages", [])
    for message in reversed(messages):
        if hasattr(message, "content") and message.__class__.__name__ in (
            "AIMessage",
            "HumanMessage",
        ):
            if message.__class__.__name__ == "AIMessage":
                return message.content

    return "No response received from agent."


# ============================================================
# Stream Agent — For Chat UI
# ============================================================

def stream_agent(agent, user_message: str, thread_id: str = "default"):
    """
    Stream the agent's response token by token.

    Args:
        agent: The compiled LangGraph agent.
        user_message: The user's question or command.
        thread_id: Conversation thread ID (for memory isolation).

    Yields:
        str: Streamed content chunks.
    """

    config = {"configurable": {"thread_id": thread_id}}

    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
        stream_mode="values",
    ):
        messages = chunk.get("messages", [])
        if messages:
            last_message = messages[-1]
            if (
                hasattr(last_message, "content")
                and last_message.__class__.__name__ == "AIMessage"
                and last_message.content
            ):
                yield last_message.content


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print("🤖 BondRisk AI Agent — Standalone Test")
    print("=" * 50)

    try:
        agent = build_agent()
        print("✅ Agent built successfully.\n")

        test_query = "Give me a portfolio summary."
        print(f"User: {test_query}\n")
        response = run_agent(agent, test_query, thread_id="test-session")
        print(f"Agent:\n{response}")

    except EnvironmentError as e:
        print(f"❌ Configuration Error:\n{e}")
    except Exception as e:
        print(f"❌ Error: {e}")
