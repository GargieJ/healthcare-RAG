
import sys
from pathlib import Path

import streamlit as st

# Make existing RAG modules importable
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from manual_rag import generate_manual_answer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Philips Healthcare AI Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1150px;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #087E8B;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-top: 5px;
    }

    .info-card {
        background-color: #F0F9FA;
        padding: 18px;
        border-radius: 12px;
        border-left: 4px solid #087E8B;
        margin-bottom: 20px;
    }

    .stChatMessage {
        border-radius: 12px;
    }

    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        padding: 12px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. PRODUCT CATALOGUE
# ==========================================

PRODUCTS = [
    "DreamStation Cellular Modem",
    "DreamWear Full Face Mask",
    "DreamWear Silicone Pillows Mask",
    "IntraSight Plus",
    "Pegasys",
    "Philips Ultrasound Products",
    "Pinnacle3",
    "Wisp Nasal Mask and Wisp Youth Nasal Mask",
    "Wisp Pediatric Nasal Mask"
]


# ==========================================
# 4. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🏥 Philips AI")

    st.caption("Healthcare Manual Assistant")

    st.divider()

    st.subheader("Product Filter")

    selected_product = st.selectbox(
        "Choose a product",
        options=["All Philips Products"] + PRODUCTS
    )

    if selected_product == "All Philips Products":
        product_filter = None
    else:
        product_filter = selected_product

    st.divider()

    st.subheader("Knowledge Base")

    st.metric("Indexed Chunks", "1,885")
    st.metric("Product Categories", "9")
    st.metric("Source Documents", "10")

    st.divider()

    st.subheader("Technology")

    st.caption("🧠 Google Gemini")
    st.caption("🔎 Semantic Search")
    st.caption("🗄️ ChromaDB")
    st.caption("📚 Philips Product Manuals")

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "This assistant provides information from indexed "
        "product manuals. Always follow the manufacturer's "
        "official instructions."
    )


# ==========================================
# 6. MAIN HEADER
# ==========================================

st.markdown(
    '<p class="main-title">Philips Healthcare AI Assistant</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Ask questions and retrieve answers grounded in Philips '
    'healthcare product manuals.'
    '</p>',
    unsafe_allow_html=True
)

st.write("")

st.markdown("""
<div class="info-card">
    <strong>Welcome!</strong><br>
    Ask questions about product usage, cleaning, setup,
    troubleshooting, and other information covered in the manuals.
    Answers are generated using retrieved manual excerpts.
</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. DISPLAY PREVIOUS MESSAGES
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "result" in message:

            result = message["result"]

            # Model information
            if result.get("model_used"):
                st.caption(
                    f"Generated using: {result['model_used']}"
                )

            # Citation verification
            verification = result.get(
                "citation_verification", {}
            )

            total = verification.get("total_citations", 0)
            verified = len(
                verification.get("verified_citations", [])
            )

            if total > 0 and verification.get("all_citations_valid"):
                st.success(
                    f"Reference check: {verified}/{total} citations "
                    "match retrieved source pages."
                )

            elif total > 0:
                st.warning(
                    f"Reference check: {verified}/{total} citations "
                    "match retrieved source pages."
                )

            else:
                st.info("No citations detected in this answer.")

            # Retrieved source passages
            chunks = result.get("retrieved_chunks", [])

            if chunks:

                with st.expander(
                    f"📚 View retrieved passages ({len(chunks)})"
                ):

                    for index, chunk in enumerate(chunks, start=1):

                        st.markdown(f"**Passage {index}**")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.caption(
                                f"Source: {chunk.get('source_file')}"
                            )

                        with col2:
                            st.caption(
                                f"Page: {chunk.get('page_number')}"
                            )

                        st.caption(
                            f"Product: {chunk.get('product_name')}"
                        )

                        st.progress(
                            max(
                                0.0,
                                min(
                                    1.0,
                                    chunk.get("similarity_score", 0.0)
                                )
                            )
                        )

                        st.caption(
                            "Similarity: "
                            f"{chunk.get('similarity_score', 0):.4f}"
                        )

                        st.write(chunk.get("text", ""))

                        if index < len(chunks):
                            st.divider()


# ==========================================
# 8. CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask something about Philips product manuals..."
)


# ==========================================
# 9. PROCESS USER QUESTION
# ==========================================

if question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate RAG answer
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching Philips manuals and generating your answer..."
        ):

            try:

                result = generate_manual_answer(
                    question=question,
                    product_name=product_filter
                )

                answer = result.get(
                    "answer",
                    "Unable to generate an answer."
                )

                st.markdown(answer)

                # Model information
                if result.get("model_used"):
                    st.caption(
                        f"Generated using: {result['model_used']}"
                    )

                # Citation verification
                verification = result.get(
                    "citation_verification", {}
                )

                total = verification.get("total_citations", 0)
                verified = len(
                    verification.get("verified_citations", [])
                )

                if total > 0 and verification.get("all_citations_valid"):
                    st.success(
                        f"Reference check: {verified}/{total} citations "
                        "match retrieved source pages."
                    )

                elif total > 0:
                    st.warning(
                        f"Reference check: {verified}/{total} citations "
                        "match retrieved source pages."
                    )

                else:
                    st.info("No citations detected in this answer.")

                # Retrieved passages
                chunks = result.get("retrieved_chunks", [])

                if chunks:

                    with st.expander(
                        f"📚 View retrieved passages ({len(chunks)})"
                    ):

                        for index, chunk in enumerate(chunks, start=1):

                            st.markdown(f"**Passage {index}**")

                            st.caption(
                                f"Source: {chunk.get('source_file')} | "
                                f"Page: {chunk.get('page_number')}"
                            )

                            st.caption(
                                f"Product: {chunk.get('product_name')}"
                            )

                            score = chunk.get("similarity_score", 0)

                            st.progress(
                                max(0.0, min(1.0, score))
                            )

                            st.caption(f"Similarity: {score:.4f}")

                            st.write(chunk.get("text", ""))

                            if index < len(chunks):
                                st.divider()

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "result": result
                })

            except Exception:
                st.error(
                    "Something went wrong while processing your "
                    "question. Please check the terminal for details."
                )

                import logging
                logging.exception("RAG query failed")
