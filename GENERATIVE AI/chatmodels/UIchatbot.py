from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Mood Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}
.stChatMessage {
    border-radius: 12px;
}
.mode-card {
    padding: 10px;
    border-radius: 10px;
    background-color: #262730;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------
model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.9
)

# ---------------- HEADER ----------------
st.title("🤖 AI Mood Chatbot")
st.caption("Choose a personality and start chatting")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("🎭 AI Mode")

    mode_choice = st.radio(
        "Select Personality",
        [
            "😡 Angry",
            "😂 Funny",
            "😢 Sad"
        ]
    )

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

# ---------------- SYSTEM PROMPT ----------------
if mode_choice == "😡 Angry":
    mode = "You are an angry AI agent. You respond aggressively and impatiently."

elif mode_choice == "😂 Funny":
    mode = "You are a funny AI agent. You respond with humor and jokes."

else:
    mode = "You are a sad AI. You respond in a melancholic and sorrowful manner."

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content=mode)
    ]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Update system prompt when mode changes
if (
    len(st.session_state.messages) > 0
    and isinstance(st.session_state.messages[0], SystemMessage)
):
    st.session_state.messages[0] = SystemMessage(content=mode)

# ---------------- DISPLAY CHAT ----------------
for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------- INPUT ----------------
prompt = st.chat_input("Type your message...")

if prompt:

    # User message
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # AI Response
    with st.spinner("Thinking..."):
        response = model.invoke(
            st.session_state.messages
        )

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": response.content
        }
    )

    with st.chat_message("assistant"):
        st.markdown(response.content)