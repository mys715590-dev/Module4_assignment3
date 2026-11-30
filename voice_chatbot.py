"""
My Project | AI Assistant Client

Start the FastAPI backend in Terminal 1:
    python -m uvicorn app:app --reload --host 127.0.0.1 --port 8999

Start this Streamlit client in Terminal 2:
    python -m streamlit run voice_chatbot.py --server.port 8501

Open:
    http://localhost:8501

The client sends requests to FastAPI. The Groq API key stays in the
backend .env file; it does not belong in this client.
"""

import json
import os

import requests
import streamlit as st
from dotenv import load_dotenv


# STEP 1: Read the backend address from the client environment.
# No Groq API key is needed in this file.
load_dotenv()
API_URL_DEFAULT = os.getenv(
    "FASTAPI_URL",
    "http://127.0.0.1:8999",
).rstrip("/")


# STEP 2: Configure the Streamlit page.
st.set_page_config(
    page_title="My Project | AI Assistant",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# STEP 3: A simple, distinctive interface.
st.markdown(
    """
    <style>
      .stApp {
        background: linear-gradient(145deg, #081321 0%, #101d32 55%, #102b35 100%);
        color: #edf4ff;
      }
      [data-testid="stSidebar"] {background: #0b1728;}
      [data-testid="stMetric"] {
        background: #14283b;
        border: 1px solid #29475c;
        padding: 14px;
        border-radius: 14px;
      }
      div.stButton > button {
        border-radius: 11px;
        border: 1px solid #34716f;
        background: #123b42;
        color: #f1fffd;
        font-weight: 600;
      }
      div.stButton > button:hover {
        border-color: #65e6cf;
        color: #65e6cf;
      }
      .hero {
        border: 1px solid #2d6868;
        border-radius: 20px;
        padding: 25px 28px;
        background: linear-gradient(105deg, #12364a, #202b4a);
        margin-bottom: 16px;
      }
      .hero .eyebrow {
        color: #70e8d2;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
      }
      .hero h1 {
        color: #ffffff;
        font-size: 37px;
        margin: 5px 0 8px;
      }
      .hero p {color: #bfd0e0; font-size: 15px; margin-bottom: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


# STEP 4: Create reusable functions to communicate with FastAPI.
def get_health(url: str):
    try:
        response = requests.get(f"{url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def call_chat(url: str, message: str, history: list):
    response = requests.post(
        f"{url}/chat",
        json={"message": message, "history": history},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def call_voice(url: str, audio_bytes: bytes, language: str, history: list):
    response = requests.post(
        f"{url}/voice",
        files={"file": ("recording.wav", audio_bytes, "audio/wav")},
        data={
            "language": language,
            "history_json": json.dumps(history),
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


# STEP 5: Keep the conversation and latest result during Streamlit reruns.
if "conversation" not in st.session_state:
    st.session_state.conversation = []

if "last_result" not in st.session_state:
    st.session_state.last_result = {}


# STEP 6: Sidebar controls.
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    api_url = st.text_input(
        "FastAPI server URL",
        value=API_URL_DEFAULT,
    ).strip().rstrip("/")

    language = st.selectbox(
        "Voice language",
        ["auto", "en", "ur"],
        format_func=lambda value: {
            "auto": "Auto detect",
            "en": "English",
            "ur": "Urdu",
        }[value],
    )

    st.caption(
        "Text and audio are sent to your FastAPI backend. "
        "The Groq key remains on the backend."
    )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.conversation = []
        st.session_state.last_result = {}
        st.rerun()


# STEP 7: Check whether the FastAPI server is available.
health = get_health(api_url) if api_url else None


# STEP 8: Display the project heading and connection status.
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">MY PROJECT / AI INTEGRATION</div>
      <h1>AI Assistant ✦</h1>
      <p>Ask by text or voice. FastAPI connects this client to the AI engine.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(3)
metric_cols[0].metric(
    "Backend",
    "Connected" if health else "Offline",
)
metric_cols[1].metric(
    "Your questions",
    sum(item["role"] == "user" for item in st.session_state.conversation),
)
metric_cols[2].metric(
    "AI model",
    health.get("llm_model", "Not available") if health else "Not connected",
)

if not health:
    st.warning(
        "FastAPI is not connected. Start app.py in another terminal, "
        "then refresh this page."
    )
elif not health.get("llm_configured"):
    st.warning(
        "The FastAPI server is running, but GROQ_API_KEY is missing "
        "from the backend .env file."
    )


# STEP 9: Keep text chat and voice input easy to find.
tab_chat, tab_voice, tab_api = st.tabs(
    ["💬 Ask AI", "🎙️ Voice input", "🔎 API details"]
)


with tab_chat:
    st.subheader("Chat with the AI")
    st.caption("Type a question and select Ask AI to send it to the FastAPI /chat endpoint.")

    for turn in st.session_state.conversation:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    with st.form("ask_ai_form", clear_on_submit=True):
        question = st.text_input(
            "Your message",
            placeholder="For example: Explain how FastAPI works.",
            max_chars=1500,
        )
        ask_clicked = st.form_submit_button(
            "✨ Ask AI",
            use_container_width=True,
            disabled=not bool(health and health.get("llm_configured")),
        )

    if ask_clicked:
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            history = st.session_state.conversation[-6:]
            st.session_state.conversation.append(
                {"role": "user", "content": question.strip()}
            )

            try:
                with st.spinner("Sending your question to the AI..."):
                    result = call_chat(api_url, question.strip(), history)

                st.session_state.last_result = result
                st.session_state.conversation.append(
                    {"role": "assistant", "content": result["reply"]}
                )
                st.rerun()

            except requests.RequestException as error:
                st.error(f"Chat request failed: {error}")
                # Remove the unsent user turn if the API request failed.
                st.session_state.conversation.pop()


with tab_voice:
    st.subheader("Ask using your voice")
    st.write(
        "Record a question. The client uploads the audio to FastAPI, "
        "where local Whisper transcribes it and Groq generates the answer."
    )

    audio_input = st.audio_input(
        "Record your question",
        sample_rate=16000,
    )

    if audio_input:
        st.audio(audio_input)

    voice_disabled = (
        audio_input is None
        or not health
        or not health.get("llm_configured")
    )

    if st.button(
        "🎙️ Send voice question",
        type="primary",
        use_container_width=True,
        disabled=voice_disabled,
    ):
        history = st.session_state.conversation[-6:]

        try:
            with st.spinner("Whisper is transcribing your audio; the AI is preparing a reply..."):
                result = call_voice(
                    api_url,
                    audio_input.getvalue(),
                    language,
                    history,
                )

            st.session_state.last_result = result
            st.session_state.conversation.append(
                {"role": "user", "content": result["transcript"]}
            )
            st.session_state.conversation.append(
                {"role": "assistant", "content": result["reply"]}
            )

            st.success("Your voice question was processed successfully.")
            st.rerun()

        except requests.RequestException as error:
            st.error(f"Voice request failed: {error}")

    latest = st.session_state.last_result

    if latest.get("transcript"):
        st.divider()
        st.markdown("**What the microphone captured**")
        st.info(latest["transcript"])

        st.markdown("**AI response**")
        st.success(latest.get("reply", ""))

        st.caption(
            f"Detected language: {latest.get('detected_language', 'N/A')} "
            f"| Processing time: {latest.get('elapsed_seconds', 'N/A')} seconds"
        )


with tab_api:
    st.subheader("FastAPI connection")
    st.caption("The backend exposes the endpoints taught in the classroom demo.")

    st.code(
        f"GET  {api_url}/health\n"
        f"POST {api_url}/chat\n"
        f"POST {api_url}/voice",
        language="http",
    )

    if api_url:
        st.link_button(
            "Open FastAPI documentation",
            f"{api_url}/docs",
            use_container_width=True,
        )

    if health:
        st.markdown("**Server health response**")
        st.json(health)

    if st.session_state.last_result:
        st.markdown("**Latest AI response data**")
        st.json(st.session_state.last_result)


st.divider()
st.caption("My Project | FastAPI + Groq + local Whisper")