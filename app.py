"""Presentation-ready Streamlit UI for MediAssist AI (local Ollama edition)."""

from __future__ import annotations

import streamlit as st

from agent import MedicalAgent
from llm import generate_answer, get_ai_settings
from rag import MedicalRAG


# ==========================================================
# APP CONFIGURATION
# ==========================================================
st.set_page_config(
    page_title="MediAssist AI | Medical Information Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

AVAILABLE_TOPICS = [
    "Headaches",
    "Tiredness and fatigue",
    "Emergency warning signs",
    "Headache danger signs",
    "Cough",
    "Common cold",
    "Fever in adults",
    "Stomach ache",
    "Insomnia and sleep problems",
]

QUICK_QUESTIONS = [
    ("🧠", "Headaches", "What are common causes of headaches?"),
    ("🌙", "Fatigue", "Why do people experience fatigue?"),
    ("🤧", "Cold symptoms", "What are common cold symptoms?"),
    ("🌡️", "Fever in adults", "What is considered a fever in adults?"),
    ("🫁", "Cough", "What are common causes of a cough?"),
    ("😴", "Sleep & insomnia", "What is insomnia and what can cause it?"),
]


# Select the local Ollama provider by default. Streamlit Cloud can switch
# to Gemini using app Secrets without changing the source code.
AI_SETTINGS = get_ai_settings()
AI_PROVIDER = AI_SETTINGS["provider"]
AI_MODEL_LABEL = AI_SETTINGS["label"]
AI_MODE_LABEL = "LOCAL SYSTEM" if AI_PROVIDER == "ollama" else "CLOUD AI"


# ==========================================================
# PRESENTATION UI STYLES
# ==========================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #142b3b;
    --muted: #657b8b;
    --teal: #087f8c;
    --teal-dark: #075b68;
    --mint: #dff7f1;
    --line: #e2ebf0;
    --surface: #ffffff;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 86% 4%, rgba(30, 185, 166, 0.08), transparent 25%),
        linear-gradient(180deg, #f7fafc 0%, #f2f7fa 100%);
    color: var(--ink);
}

.block-container {
    max-width: 1380px;
    padding-top: 1.35rem;
    padding-bottom: 2.7rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102d3c 0%, #123d4b 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] > div {
    background: transparent;
}
section[data-testid="stSidebar"] * {
    color: #e8f3f5;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #b8cbd2;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(225,245,248,0.15);
}
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.18);
    color: #ffffff;
    border-radius: 12px;
    min-height: 43px;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.16);
    border-color: #6bd6c7;
    color: #ffffff;
}

/* Brand mark in sidebar */
.side-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0 18px 0;
}
.side-logo {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 46px;
    height: 46px;
    border-radius: 15px;
    background: linear-gradient(135deg, #38c7b1, #087f8c);
    box-shadow: 0 8px 22px rgba(0,0,0,0.18);
    font-size: 23px;
}
.side-brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 20px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.5px;
}
.side-brand-caption {
    font-size: 11px;
    color: #a9c2cb;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    margin-top: 1px;
}
.side-section-title {
    color: #80ddd0;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin: 12px 0 10px 0;
}
.side-feature {
    padding: 8px 10px;
    margin: 5px 0;
    border-radius: 9px;
    background: rgba(255,255,255,0.055);
    color: #e4f0f2;
    font-size: 13px;
}
.side-status {
    padding: 11px 12px;
    border: 1px solid rgba(115,220,202,0.24);
    border-radius: 12px;
    background: rgba(55,188,167,0.11);
    color: #c9f6ed;
    font-size: 12px;
    line-height: 1.55;
    margin: 8px 0;
}

/* Top status line */
.topline {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 0 0 15px 0;
}
.topline-left {
    color: #718795;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.6px;
    text-transform: uppercase;
}
.topline-right {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border-radius: 99px;
    padding: 6px 11px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .3px;
}
.pill-live {
    background: #e2f8ef;
    color: #167455;
    border: 1px solid #c7eedc;
}
.pill-mode {
    background: #e9f2f8;
    color: #42647a;
    border: 1px solid #d9e7ef;
}

/* Hero */
.hero-card {
    position: relative;
    overflow: hidden;
    border-radius: 24px;
    padding: 33px 36px;
    color: #ffffff;
    background: linear-gradient(112deg, #103b4a 0%, #087f8c 53%, #14a99b 100%);
    box-shadow: 0 16px 38px rgba(12, 89, 103, 0.17);
    margin-bottom: 19px;
}
.hero-card:before {
    content: '';
    position: absolute;
    width: 320px;
    height: 320px;
    border-radius: 50%;
    right: -88px;
    top: -155px;
    border: 1px solid rgba(255,255,255,0.17);
    box-shadow: 0 0 0 28px rgba(255,255,255,0.035), 0 0 0 58px rgba(255,255,255,0.025);
}
.hero-card:after {
    content: '';
    position: absolute;
    width: 180px;
    height: 180px;
    border-radius: 50%;
    right: 150px;
    bottom: -135px;
    background: rgba(255,255,255,0.07);
}
.hero-content {
    position: relative;
    z-index: 1;
    max-width: 780px;
}
.hero-kicker {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 12px;
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 99px;
    background: rgba(255,255,255,0.12);
    color: #d9fffa;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(27px, 3.2vw, 42px);
    line-height: 1.13;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #ffffff;
    margin: 17px 0 10px 0;
}
.hero-copy {
    max-width: 700px;
    color: #d9f3f2;
    font-size: 15px;
    line-height: 1.7;
    margin: 0;
}
.hero-meta {
    display: flex;
    gap: 9px;
    flex-wrap: wrap;
    margin-top: 21px;
}
.hero-meta span {
    padding: 7px 11px;
    border-radius: 9px;
    background: rgba(3,42,55,0.24);
    border: 1px solid rgba(255,255,255,0.13);
    color: #e8fffc;
    font-size: 11px;
    font-weight: 600;
}

/* KPI cards */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e3edf1;
    border-radius: 16px;
    padding: 15px 18px;
    box-shadow: 0 5px 18px rgba(21,61,77,0.045);
}
div[data-testid="stMetricLabel"] {
    color: #6b8290;
    font-size: 12px;
    font-weight: 600;
}
div[data-testid="stMetricValue"] {
    color: #173849;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

/* Section headings */
.section-head {
    display: flex;
    align-items: end;
    justify-content: space-between;
    gap: 12px;
    margin: 25px 0 6px 0;
}
.section-title {
    color: #173849;
    font-family: 'Manrope', sans-serif;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -.4px;
}
.section-subtitle {
    color: #7a8e9b;
    font-size: 12px;
}

/* Question buttons */
.stButton > button {
    min-height: 55px;
    width: 100%;
    border-radius: 13px;
    border: 1px solid #dfe9ee;
    background: #ffffff;
    color: #29495a;
    font-weight: 700;
    font-size: 13px;
    box-shadow: 0 4px 12px rgba(20,59,76,0.035);
    transition: all .15s ease-in-out;
}
.stButton > button:hover {
    border-color: #55bdb1;
    color: #087f8c;
    background: #f4fffc;
    transform: translateY(-1px);
}

/* Medical notice cards */
.notice-card {
    min-height: 68px;
    height: 100%;
    border-radius: 14px;
    padding: 13px 15px;
    display: flex;
    align-items: flex-start;
    gap: 11px;
    font-size: 12px;
    line-height: 1.55;
}
.notice-info {
    background: #edf6fb;
    border: 1px solid #dcecf5;
    color: #476779;
}
.notice-alert {
    background: #fff8e9;
    border: 1px solid #f4e6c6;
    color: #80632a;
}
.notice-icon { font-size: 18px; }
.notice-title { font-weight: 800; display: block; margin-bottom: 2px; }

/* Chat panel */
.chat-panel {
    background: rgba(255,255,255,0.72);
    border: 1px solid #e2ebf0;
    border-radius: 20px;
    padding: 17px 18px 7px 18px;
    margin-top: 10px;
}
div[data-testid="stChatMessage"] {
    border: 1px solid #e3edf1;
    border-radius: 16px;
    background: #ffffff;
    padding: 14px 16px;
    box-shadow: 0 4px 15px rgba(21,61,77,0.035);
    margin-bottom: 12px;
}
div[data-testid="stChatInput"] {
    border: 1px solid #d6e5eb;
    border-radius: 16px;
    box-shadow: 0 6px 22px rgba(14,68,84,0.07);
}
div[data-testid="stChatInput"]:focus-within {
    border-color: #37ab9d;
    box-shadow: 0 0 0 3px rgba(55,171,157,0.12);
}

/* Expander styling */
details[data-testid="stExpander"] {
    border: 1px solid #e1ebef;
    border-radius: 13px;
    background: #fbfdfe;
}

/* Footer */
.footer-wrap {
    border-top: 1px solid #e0e9ee;
    margin-top: 28px;
    padding: 18px 0 4px 0;
    display: flex;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    color: #81939e;
    font-size: 11px;
}
.footer-brand { color: #426477; font-weight: 800; }

@media (max-width: 800px) {
    .hero-card { padding: 25px 22px; }
    .hero-title { letter-spacing: -.7px; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================================
# CACHED AGENT INITIALIZATION
# ==========================================================
@st.cache_resource(show_spinner=False)
def load_agent() -> MedicalAgent:
    rag = MedicalRAG()
    return MedicalAgent(rag)


# ==========================================================
# SESSION STATE
# ==========================================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ==========================================================
# SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown(
        """
<div class="side-brand">
  <div class="side-logo">🩺</div>
  <div>
    <div class="side-brand-name">MediAssist AI</div>
    <div class="side-brand-caption">Health information companion</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section-title">Platform modules</div>', unsafe_allow_html=True)
    features = [
        "✦  AI conversational assistant",
        "✦  Medical knowledge base",
        "✦  FAISS semantic retrieval",
        "✦  Retrieval-Augmented Generation",
        "✦  Agent decision routing",
        "✦  Emergency phrase screening",
        "✦  Source-linked responses",
    ]
    for feature in features:
        st.markdown(f'<div class="side-feature">{feature}</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-section-title">AI runtime</div>', unsafe_allow_html=True)
    if AI_PROVIDER == "ollama":
        runtime_html = '<div class="side-status">● &nbsp; Llama 3 / Ollama (local)<br>● &nbsp; FAISS vector index<br>● &nbsp; Sentence Transformers</div>'
    else:
        runtime_html = f'<div class="side-status">● &nbsp; Gemini cloud model<br>● &nbsp; FAISS vector index<br>● &nbsp; Sentence Transformers</div>'
    st.markdown(runtime_html, unsafe_allow_html=True)
    if AI_PROVIDER == "gemini":
        st.warning("Cloud AI privacy notice: questions are sent to Google Gemini. Use fictional demo questions only; do not enter real patient details or identifiable health information. Google's Gemini free-tier content may be used to improve its products.")

    st.markdown('<div class="side-section-title">Knowledge collection</div>', unsafe_allow_html=True)
    st.caption(f"{len(AVAILABLE_TOPICS)} curated topic areas currently indexed")
    st.caption("Headache · Fatigue · Emergency signs · Cough · Cold · Fever · Stomach · Insomnia")

    st.divider()
    if st.button("＋  New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown(
        '<div style="font-size:11px;color:#a9c2cb;line-height:1.6;margin-top:10px;">Academic prototype • Educational information only</div>',
        unsafe_allow_html=True,
    )


# ==========================================================
# MAIN HEADER
# ==========================================================
st.markdown(
    f"""
<div class="topline">
  <div class="topline-left">Medical information intelligence</div>
  <div class="topline-right">
    <span class="pill pill-live">● {AI_MODE_LABEL}</span>
    <span class="pill pill-mode">RAG + AGENTIC AI</span>
  </div>
</div>
<div class="hero-card">
  <div class="hero-content">
    <span class="hero-kicker">✦ &nbsp; AI-ASSISTED HEALTH INFORMATION</span>
    <div class="hero-title">Understand symptoms.<br>Explore trusted information.</div>
    <p class="hero-copy">Ask a health-related question and let MediAssist retrieve relevant passages from its medical knowledge base before generating a clear, source-linked explanation.</p>
    <div class="hero-meta">
      <span>🧠 {AI_MODEL_LABEL}</span>
      <span>⌕ FAISS retrieval</span>
      <span>◎ Explainable agent flow</span>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ==========================================================
# SUMMARY CARDS
# ==========================================================
metric_cols = st.columns(3, gap="medium")
with metric_cols[0]:
    st.metric("Knowledge areas", f"{len(AVAILABLE_TOPICS):02d}", help="Topic areas represented in the current local knowledge file")
with metric_cols[1]:
    st.metric("Language model", AI_MODEL_LABEL, help="Configured language-model provider")
with metric_cols[2]:
    st.metric("Retrieval", "FAISS", help="Vector similarity search over medical passages")


# ==========================================================
# SAFETY NOTICES
# ==========================================================
notice_left, notice_right = st.columns(2, gap="medium")
with notice_left:
    st.markdown(
        '<div class="notice-card notice-info"><span class="notice-icon">ⓘ</span><div><span class="notice-title">Educational information</span>This prototype provides general health information. It does not diagnose conditions or recommend treatment.</div></div>',
        unsafe_allow_html=True,
    )
with notice_right:
    st.markdown(
        '<div class="notice-card notice-alert"><span class="notice-icon">⚠</span><div><span class="notice-title">Urgent symptoms</span>For potentially serious symptoms, seek urgent professional care. Do not delay care to use this assistant.</div></div>',
        unsafe_allow_html=True,
    )

if AI_PROVIDER == "gemini":
    st.warning(
        "Cloud AI privacy notice: questions are sent to Google Gemini for response generation. "
        "Use fictional demonstration questions only; do not enter real patient details or identifiable health information. "
        "Google's Gemini free-tier terms state that submitted content may be used to improve its products."
    )


# ==========================================================
# QUICK START PROMPTS
# ==========================================================
if not st.session_state.messages:
    st.markdown(
        '<div class="section-head"><div><div class="section-title">Start with a topic</div><div class="section-subtitle">Choose a suggested question or type your own below.</div></div></div>',
        unsafe_allow_html=True,
    )

    prompt_cols = st.columns(3, gap="small")
    for index, (emoji, label, prompt) in enumerate(QUICK_QUESTIONS):
        with prompt_cols[index % 3]:
            if st.button(f"{emoji}  {label}", key=f"quick_{index}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()


# ==========================================================
# CHAT SECTION
# ==========================================================
st.markdown(
    '<div class="section-head"><div><div class="section-title">Assistant workspace</div><div class="section-subtitle">Your conversation, retrieved evidence and agent activity.</div></div></div>',
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.markdown(
        """
<div style="border:1px dashed #cbdde5;background:rgba(255,255,255,.72);border-radius:18px;padding:25px 22px;text-align:center;margin:12px 0 16px 0;">
  <div style="font-size:30px;margin-bottom:8px;">✧</div>
  <div style="font-family:Manrope,sans-serif;font-size:17px;font-weight:800;color:#24485a;">Your AI conversation starts here</div>
  <div style="font-size:13px;color:#78909d;margin-top:6px;">Try one of the suggested topics above, or ask a question in your own words.</div>
</div>
""",
        unsafe_allow_html=True,
    )


# Display conversation history.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("emergency"):
            st.error(message["content"])
        elif message.get("no_relevant_info"):
            st.info(message["content"])
        else:
            st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📚  Medical sources", expanded=True):
                for source in message["sources"]:
                    title = source.get("title", "Medical reference")
                    url = source.get("url", "")
                    publisher = source.get("source", "Reference")
                    if url:
                        st.markdown(f"- [{title}]({url}) · {publisher}")
                    else:
                        st.markdown(f"- **{title}** · {publisher}")

        if message.get("trace"):
            with st.expander("◎  Agent decision trace"):
                st.markdown(f"**Detected topic:** `{message.get('intent', 'N/A')}`")
                st.markdown(f"**Selected action:** `{message.get('action', 'N/A')}`")
                st.divider()
                for step_number, step in enumerate(message["trace"], start=1):
                    st.markdown(f"**{step_number:02d}**  {step}")

        if message.get("retrieval_details"):
            with st.expander("⌕  Retrieved passages"):
                for passage_number, doc in enumerate(message["retrieval_details"], start=1):
                    st.markdown(f"**Passage {passage_number} · {doc.get('title', 'Medical information')}**")
                    st.caption(
                        f"Retrieval score: {doc.get('score', 0):.3f} · Not a medical confidence score"
                    )
                    matched_terms = doc.get("matched_terms", [])
                    if matched_terms:
                        st.caption("Matched terms: " + ", ".join(matched_terms))
                    st.write(doc.get("text", ""))
                    st.divider()


# ==========================================================
# INPUT AND RESPONSE GENERATION
# ==========================================================
typed_input = st.chat_input("Ask about a symptom or general health topic…")
user_input = st.session_state.pending_prompt or typed_input
st.session_state.pending_prompt = None

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    answer = ""
    sources = []
    retrieval_details = []
    trace = []
    action = ""
    intent = "unknown"
    emergency = False
    no_relevant_info = False

    with st.chat_message("assistant"):
        try:
            with st.spinner("Preparing the medical assistant…"):
                agent = load_agent()

            with st.spinner("Reviewing your question and selecting an action…"):
                result = agent.run(user_input)

            action = result["action"]
            intent = result["intent"]
            trace = result["trace"]
            retrieval_details = result["documents"]

            if action == "emergency_guidance":
                emergency = True
                answer = (
                    "⚠️ **Potential emergency warning sign detected.**\n\n"
                    "Your message contains a phrase associated with a potentially urgent symptom. "
                    "If this is happening now, contact local emergency services or go to the nearest "
                    "emergency department immediately. Do not delay medical care to use this assistant.\n\n"
                    "This keyword-based screening tool is not a validated triage system and cannot determine whether an emergency is present."
                )
                st.error(answer)

            elif action == "list_topics":
                answer = "**Topics currently represented in the medical knowledge base:**\n\n" + "\n".join(
                    f"- {topic}" for topic in AVAILABLE_TOPICS
                )
                st.markdown(answer)

            elif action == "no_relevant_information":
                no_relevant_info = True
                answer = (
                    "I couldn't find sufficiently relevant information about this topic in my current medical knowledge base.\n\n"
                    "I don't want to provide an unsupported medical answer. Please consult a qualified healthcare professional "
                    "or a reliable medical information source.\n\n"
                    "**Topics currently covered:** " + ", ".join(AVAILABLE_TOPICS) + "."
                )
                st.info(answer)

            elif action == "generate_answer":
                context_parts = []
                seen_urls = set()

                for passage_number, doc in enumerate(retrieval_details, start=1):
                    context_parts.append(
                        f"DOCUMENT {passage_number}\n"
                        f"Title: {doc['title']}\n"
                        f"Source: {doc['source']}\n"
                        f"Content: {doc['text']}"
                    )

                    source_url = doc.get("url", "")
                    if source_url and source_url not in seen_urls:
                        seen_urls.add(source_url)
                        sources.append({
                            "title": doc.get("title", "Medical reference"),
                            "source": doc.get("source", "Reference"),
                            "url": source_url,
                        })

                context = "\n\n".join(context_parts)

                system_instruction = (
                    "You are MediAssist AI, an educational medical information assistant. "
                    "Use only the supplied retrieved passages for factual medical claims. "
                    "Do not diagnose, prescribe medicines or dosages, invent facts, or invent sources. "
                    "Explain information clearly, state when context is limited, avoid false reassurance, "
                    "and recommend professional medical evaluation when appropriate. "
                    "This is not a substitute for professional healthcare."
                )
                user_prompt = (
                    f"Question: {user_input}\n\n"
                    f"Detected topic: {intent}\n\n"
                    f"Retrieved medical passages:\n{context}\n\n"
                    "Answer using only the retrieved information. If the passages do not answer the question, say so."
                )

                with st.spinner("Generating an explanation grounded in retrieved passages…"):
                    answer = generate_answer(
                        system_instruction=system_instruction,
                        user_prompt=user_prompt,
                        settings=AI_SETTINGS,
                    )
                st.markdown(answer)

                if sources:
                    with st.expander("📚  Medical sources used", expanded=True):
                        for source in sources:
                            st.markdown(
                                f"- [{source['title']}]({source['url']}) · {source['source']}"
                            )

                if retrieval_details:
                    with st.expander("⌕  View retrieved passages"):
                        for passage_number, doc in enumerate(retrieval_details, start=1):
                            st.markdown(
                                f"**Passage {passage_number} · {doc['title']}**"
                            )
                            st.caption(
                                f"Retrieval score: {doc['score']:.3f} · Not a medical confidence score"
                            )
                            if doc.get("matched_terms"):
                                st.caption("Matched terms: " + ", ".join(doc["matched_terms"]))
                            st.write(doc["text"])
                            st.divider()

            # Show the agent trace for every completed decision.
            if trace:
                with st.expander("◎  Agent decision trace"):
                    st.markdown(f"**Detected topic:** `{intent}`")
                    st.markdown(f"**Selected action:** `{action}`")
                    st.divider()
                    for step_number, step in enumerate(trace, start=1):
                        st.markdown(f"**{step_number:02d}**  {step}")

        except Exception as exc:
            answer = (
                "The application could not process this question. Check the configured AI provider "
                "and try again. For local mode, make sure Ollama is running; for cloud mode, "
                "check the Gemini API key and model access."
            )
            st.error(answer)
            with st.expander("Technical error details"):
                st.code(str(exc))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "retrieval_details": retrieval_details,
        "trace": trace,
        "action": action,
        "intent": intent,
        "emergency": emergency,
        "no_relevant_info": no_relevant_info,
    })


# ==========================================================
# FOOTER
# ==========================================================
st.markdown(
    """
<div class="footer-wrap">
  <div><span class="footer-brand">MediAssist AI</span> &nbsp;·&nbsp; RAG-based Agentic AI academic prototype</div>
  <div>Educational information only · Not a diagnostic or treatment service</div>
</div>
""",
    unsafe_allow_html=True,
)
